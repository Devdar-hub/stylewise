# StyleWise: Azure Multimodal Recommendation Bot

StyleWise is an intelligent fashion recommendation bot that accepts text, voice, and image inputs, then recommends products from a fashion catalog. It is built for an HD-level cloud AI assignment because it includes a clear target purpose, a defined dataset, Azure AI service integration points, explainable ranking, and an architectural flowchart.

## Target Purpose

The bot helps a shopper choose fashion items for a specific occasion, season, budget, and sustainability preference. A user can type a request, upload a voice note, and upload an outfit/inspiration image. The system fuses these signals into one preference profile and returns ranked recommendations with reasons.

## Dataset

`data/fashion_catalog.csv` is the recommendation dataset. It contains:

- Product ID, name, category, gender, occasion, season, colour, style
- Price in AUD
- Sustainability score
- Product image URL
- Human description and searchable tags

For a production submission, this CSV represents a retailer inventory feed. The provided `seed_azure_search.py` script uploads it into Azure AI Search.

## Azure Services To Create

1. Azure OpenAI in Azure AI Foundry
   - Deploy `gpt-4o-mini` for cost-effective explanation generation, or `gpt-4o` for stronger multimodal reasoning.
   - Used in `azure_clients.py`, function `generate_recommendation_response()`.

2. Azure AI Speech
   - Create a Speech resource, preferably in `australiaeast` if available.
   - Used in `azure_clients.py`, function `transcribe_audio()`.

3. Azure AI Vision
   - Create an Azure AI Vision / Computer Vision resource.
   - Used in `azure_clients.py`, function `analyze_image()`.

4. Azure AI Search
   - Create a Search service and index named `fashion-products`.
   - Used in `azure_clients.py`, function `search_products()`.
   - Seeded by `seed_azure_search.py`.

5. Azure App Service
   - Create a Python Linux Web App to host the Streamlit application.
   - Use Application Insights for monitoring.

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

The app runs without Azure keys by using local TF-IDF retrieval and a deterministic explanation fallback. Add real keys to `.env` for the cloud version.

## Azure Configuration

Fill these values in `.env` or App Service application settings:

```text
AZURE_OPENAI_ENDPOINT=https://<your-openai-resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_SPEECH_KEY=<key>
AZURE_SPEECH_REGION=australiaeast
AZURE_VISION_ENDPOINT=https://<your-vision-resource>.cognitiveservices.azure.com
AZURE_VISION_KEY=<key>
AZURE_SEARCH_ENDPOINT=https://<your-search-service>.search.windows.net
AZURE_SEARCH_KEY=<key>
AZURE_SEARCH_INDEX=fashion-products
```

Then seed Azure AI Search:

```powershell
python seed_azure_search.py
```
## Architecture Flowchart

The Mermaid source is in `docs/architecture.mmd`.

```mermaid
flowchart TD
    U["User: text prompt, voice note, outfit/product image"] --> UI["Streamlit Bot UI"]
    UI --> V1{"Voice uploaded?"}
    V1 -- yes --> SPEECH["Azure AI Speech: speech-to-text"]
    SPEECH --> NLU["Unified preference text"]
    V1 -- no --> NLU
    UI --> I1{"Image uploaded?"}
    I1 -- yes --> VISION["Azure AI Vision: caption + tags"]
    VISION --> NLU
    I1 -- no --> NLU
    NLU --> RETRIEVE["Azure AI Search or local TF-IDF retrieval"]
    RETRIEVE --> CATALOG["Fashion product catalog"]
    CATALOG --> RANK["Weighted ranker"]
    RANK --> LLM["Azure OpenAI GPT deployment"]
    LLM --> OUT["Personalised recommendation"]
    OUT --> UI
```

