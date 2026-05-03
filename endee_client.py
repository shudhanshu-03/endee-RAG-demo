import requests
import logging
import time
try:
    import msgpack
    _MSGPACK_AVAILABLE = True
except ImportError:
    _MSGPACK_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_RETRIES = 3
RETRY_BACKOFF = [1, 2, 4]  # seconds between retries
REQUEST_TIMEOUT = 10  # seconds


def _with_retry(fn, *args, **kwargs):
    """Execute fn(*args, **kwargs) with exponential backoff retry."""
    last_exc = None
    for attempt, wait in enumerate(RETRY_BACKOFF):
        try:
            return fn(*args, **kwargs)
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            last_exc = e
            if attempt < MAX_RETRIES - 1:
                logger.warning(f"Request failed (attempt {attempt + 1}/{MAX_RETRIES}), retrying in {wait}s... [{e}]")
                time.sleep(wait)
    raise last_exc


class EndeeClient:
    """
    Hardened Python client for the Endee Vector Database HTTP API.
    Features: retry logic, timeouts, and helper methods.
    """

    def __init__(self, base_url="http://localhost:8080", token=None):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if token:
            self.headers["Authorization"] = token

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def check_health(self):
        """Returns health dict on success, None on failure."""
        url = f"{self.base_url}/api/v1/health"
        try:
            response = _with_retry(
                requests.get, url, headers=self.headers, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Health check failed at {url}: {e}")
            return None

    def is_alive(self) -> bool:
        """Quick boolean health check."""
        return self.check_health() is not None

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def create_index(self, index_name: str, dim: int, space_type: str = "cosine", precision: str = "int16") -> bool:
        """Create a new index. Returns True on success or if already exists."""
        url = f"{self.base_url}/api/v1/index/create"
        payload = {
            "index_name": index_name,
            "dim": dim,
            "space_type": space_type,
            "precision": precision,
        }
        try:
            response = _with_retry(
                requests.post, url, headers=self.headers, json=payload, timeout=REQUEST_TIMEOUT
            )
            if response.status_code == 200:
                logger.info(f"Index '{index_name}' created successfully.")
                return True
            elif response.status_code == 409:
                logger.info(f"Index '{index_name}' already exists — skipping creation.")
                return True
            else:
                logger.error(f"Failed to create index '{index_name}'. HTTP {response.status_code}: {response.text}")
                return False
        except Exception as e:
            logger.error(f"Exception creating index '{index_name}': {e}")
            return False

    def delete_index(self, index_name: str) -> bool:
        """Delete an existing index."""
        url = f"{self.base_url}/api/v1/index/{index_name}"
        try:
            response = _with_retry(
                requests.delete, url, headers=self.headers, timeout=REQUEST_TIMEOUT
            )
            if response.status_code in (200, 204):
                logger.info(f"Index '{index_name}' deleted.")
                return True
            elif response.status_code == 404:
                logger.info(f"Index '{index_name}' not found — nothing to delete.")
                return True
            else:
                logger.error(f"Failed to delete index '{index_name}'. HTTP {response.status_code}: {response.text}")
                return False
        except Exception as e:
            logger.error(f"Exception deleting index '{index_name}': {e}")
            return False

    def list_indexes(self):
        """List all indexes. Returns list or None on failure."""
        url = f"{self.base_url}/api/v1/index/list"
        try:
            response = _with_retry(
                requests.get, url, headers=self.headers, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Failed to list indexes: {e}")
            return None

    # ------------------------------------------------------------------
    # Vector operations
    # ------------------------------------------------------------------

    def insert_vectors(self, index_name: str, vectors: list) -> bool:
        """
        Insert vectors into the index.
        Each vector is a dict: {"id": str, "vector": list[float], "meta": str (JSON)}
        Returns True on success.
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/vector/insert"
        try:
            response = _with_retry(
                requests.post, url, headers=self.headers, json=vectors, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()
            logger.info(f"Inserted {len(vectors)} vectors into '{index_name}'.")
            return True
        except Exception as e:
            logger.error(f"Failed to insert vectors into '{index_name}': {e}")
            return False

    def search(self, index_name: str, query_vector: list, k: int = 5, filters: dict = None) -> list:
        """
        Search the index for the k nearest neighbors.
        Endee returns results in MessagePack binary format as a list of
        [distance, id, meta_bytes] triples.
        Returns a list of normalized result dicts: {distance, id, meta}.
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/search"
        payload = {"k": k, "vector": query_vector}
        if filters:
            payload["filter"] = filters
        try:
            response = _with_retry(
                requests.post, url, headers=self.headers, json=payload, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()

            # Empty body = no results (e.g. index has 0 vectors)
            if not response.content:
                return []

            # Endee responds with MessagePack binary, not JSON
            if _MSGPACK_AVAILABLE:
                raw = msgpack.unpackb(response.content, raw=False)
            else:
                # Fallback: try JSON (older Endee builds)
                raw = response.json()

            # Normalize to list of dicts
            results = []
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, (list, tuple)) and len(item) >= 3:
                        # [distance, id, meta_bytes]
                        dist, doc_id, meta = item[0], item[1], item[2]
                        meta_str = meta.decode("utf-8") if isinstance(meta, bytes) else str(meta)
                        results.append({"distance": dist, "id": doc_id, "meta": meta_str})
                    elif isinstance(item, dict):
                        results.append(item)
                return results
            # Wrapped format
            return raw.get("results", raw.get("data", []))

        except requests.exceptions.HTTPError as e:
            logger.error(f"Search HTTP error in '{index_name}': {e} | Response: {e.response.text if e.response else ''}")
            raise
        except Exception as e:
            logger.error(f"Search failed in '{index_name}': {e}")
            raise
