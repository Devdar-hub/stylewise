from __future__ import annotations

import os

import pandas as pd
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchableField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
)
from dotenv import load_dotenv


DEFAULT_INDEX_NAME = "fashion-products"
REQUIRED_ENV = ["AZURE_SEARCH_ENDPOINT", "AZURE_SEARCH_KEY"]


def build_index(index_name: str) -> SearchIndex:
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="name", type=SearchFieldDataType.String),
        SearchableField(name="category", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="gender", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="occasion", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="season", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="color", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="style", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="price_aud", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SimpleField(name="sustainability_score", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SearchableField(name="description", type=SearchFieldDataType.String),
        SearchableField(name="tags", type=SearchFieldDataType.String),
        SimpleField(name="image_url", type=SearchFieldDataType.String),
    ]
    semantic_config = SemanticConfiguration(
        name="fashion-semantic-config",
        prioritized_fields=SemanticPrioritizedFields(
            title_field=SemanticField(field_name="name"),
            content_fields=[
                SemanticField(field_name="description"),
                SemanticField(field_name="tags"),
                SemanticField(field_name="occasion"),
                SemanticField(field_name="style"),
            ],
        ),
    )
    return SearchIndex(
        name=index_name,
        fields=fields,
        semantic_search=SemanticSearch(configurations=[semantic_config]),
    )


def main() -> None:
    load_dotenv()
    missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
    if missing:
        missing_text = ", ".join(missing)
        raise SystemExit(
            f"Missing required Azure Search setting(s): {missing_text}\n"
            "Create a .env file from .env.example and fill in your Azure AI Search endpoint and key."
        )

    endpoint = os.environ["AZURE_SEARCH_ENDPOINT"]
    key = os.environ["AZURE_SEARCH_KEY"]
    index_name = os.getenv("AZURE_SEARCH_INDEX", DEFAULT_INDEX_NAME)
    credential = AzureKeyCredential(key)

    index_client = SearchIndexClient(endpoint=endpoint, credential=credential)
    index_client.create_or_update_index(build_index(index_name))

    catalog = pd.read_csv("data/fashion_catalog.csv").fillna("")
    docs = catalog.to_dict(orient="records")
    search_client = SearchClient(endpoint=endpoint, index_name=index_name, credential=credential)
    result = search_client.upload_documents(documents=docs)
    uploaded = sum(1 for item in result if item.succeeded)
    print(f"Uploaded {uploaded}/{len(docs)} products to Azure AI Search index '{index_name}'.")


if __name__ == "__main__":
    main()
