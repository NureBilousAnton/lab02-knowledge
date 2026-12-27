import shutil

import chromadb
import pytest

from kb.config import PROJECT
from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore
from kb.tools import KnowledgeTools


@pytest.fixture
def vault(tmp_path):
    return shutil.copytree(PROJECT / "../kb-vault", tmp_path / "vault")


@pytest.fixture
def client(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path / "chroma"))


@pytest.fixture
def store(client):
    return KnowledgeStore(HashEmbedder(), "test_kb", client)


@pytest.fixture
def tools(vault, store):
    index_vault(vault, store, 800)

    return KnowledgeTools(store, vault, top_k=4, max_distance=0.9)
