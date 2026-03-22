import requests
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EndeeClient:
    """
    A lightweight Python client wrapper for Endee Vector Database HTTP API.
    """
    def __init__(self, base_url="http://localhost:8080", token=None):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json"}
        if token:
            self.headers["Authorization"] = token

    def check_health(self):
        url = f"{self.base_url}/api/v1/health"
        try:
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Failed to connect to Endee at {url}: {e}")
            return None

    def create_index(self, index_name, dim, space_type="cosine", precision="int16"):
        """
        Creates a new index in Endee.
        """
        url = f"{self.base_url}/api/v1/index/create"
        payload = {
            "index_name": index_name,
            "dim": dim,
            "space_type": space_type,
            "precision": precision
        }
        response = requests.post(url, headers=self.headers, json=payload)
        # Endee returns 200 on success, or 409 if already exists. We can ignore 409 if we just want to ensure it works.
        if response.status_code == 200:
            logger.info(f"Index '{index_name}' created successfully.")
            return True
        elif response.status_code == 409:
            logger.info(f"Index '{index_name}' already exists.")
            return True
        else:
            logger.error(f"Failed to create index '{index_name}'. HTTP {response.status_code}: {response.text}")
            return False

    def insert_vectors(self, index_name, vectors):
        """
        Inserts vectors into the index.
        vectors should be a list of dicts. Example:
        [{"id": "doc1", "vector": [0.1, ...], "meta": "{\"text\": \"Snippet\"}"}]
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/vector/insert"
        response = requests.post(url, headers=self.headers, json=vectors)
        response.raise_for_status()
        logger.info(f"Inserted {len(vectors)} vectors into '{index_name}'.")
        return response.text

    def search(self, index_name, query_vector, k=5):
        """
        Searches the index.
        """
        url = f"{self.base_url}/api/v1/index/{index_name}/search"
        payload = {
            "k": k,
            "vector": query_vector
        }
        response = requests.post(url, headers=self.headers, json=payload)
        response.raise_for_status()
        return response.json()
