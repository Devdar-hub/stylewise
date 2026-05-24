from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from azure_clients import analyze_image, generate_recommendation_response, search_products, transcribe_audio
from recommender import FashionRecommender, UserContext


load_dotenv()

st.set_page_config(page_title="StyleWise Multimodal Recommender", page_icon="SW", layout="wide")


@st.cache_resource
def get_recommender() -> FashionRecommender:
    return FashionRecommender()


def service_status() -> dict[str, bool]:
    return {
        "Azure OpenAI": bool(os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY")),
        "Azure AI Speech": bool(os.getenv("AZURE_SPEECH_KEY") and os.getenv("AZURE_SPEECH_REGION")),
        "Azure AI Vision": bool(os.getenv("AZURE_VISION_ENDPOINT") and os.getenv("AZURE_VISION_KEY")),
        "Azure AI Search": bool(os.getenv("AZURE_SEARCH_ENDPOINT") and os.getenv("AZURE_SEARCH_KEY")),
    }


def render_status() -> None:
    st.sidebar.subheader("Cloud service status")
    for name, enabled in service_status().items():
        st.sidebar.write(f"{'Connected' if enabled else 'Local fallback'} - {name}")


render_status()

st.title("StyleWise")
st.caption("Multimodal Azure AI fashion recommendation bot for text, voice, and image-based product discovery.")

left, right = st.columns([0.9, 1.1], gap="large")

with left:
    st.subheader("User input")
    text_request = st.text_area(
        "Text request",
        value="I need a smart casual outfit for a winter dinner under $180, preferably sustainable.",
        height=120,
    )
    audio_file = st.file_uploader("Optional voice request (.wav, PCM 16-bit)", type=["wav"])
    image_file = st.file_uploader("Optional outfit or inspiration image", type=["jpg", "jpeg", "png"])

    budget = st.slider("Budget per item (AUD)", min_value=30, max_value=300, value=180, step=10)
    occasion = st.selectbox(
        "Occasion",
        ["Any", "casual", "smart casual", "business", "dinner", "travel", "evening"],
        index=2,
    )
    season = st.selectbox("Season", ["Any", "summer", "winter", "spring", "autumn", "all-season"], index=2)
    sustainability_weight = st.slider("Sustainability importance", 0.0, 0.4, 0.2, 0.05)
    submitted = st.button("Generate recommendation", type="primary", use_container_width=True)

with right:
    st.subheader("Recommendation")
    if submitted:
        transcript = ""
        image_analysis = {"caption": "", "tags": [], "source": "not-provided"}

        if audio_file:
            with st.spinner("Transcribing voice input with Azure AI Speech..."):
                transcript = transcribe_audio(audio_file.getvalue(), suffix=f".{audio_file.name.split('.')[-1]}")

        if image_file:
            st.image(image_file, caption="Uploaded visual preference", width=320)
            with st.spinner("Analysing image with Azure AI Vision..."):
                image_analysis = analyze_image(image_file.getvalue())

        combined_request = "\n".join(part for part in [text_request, transcript] if part).strip()
        context = UserContext(
            text=combined_request,
            image_caption=image_analysis.get("caption", ""),
            image_tags=" ".join(image_analysis.get("tags", [])),
            budget=budget,
            occasion=occasion,
            season=season,
            sustainability_weight=sustainability_weight,
        )

        recommender = get_recommender()
        local_recommendations = recommender.recommend(context, top_k=5)
        azure_search_matches = search_products(context.retrieval_query, top_k=5)
        recommendations = azure_search_matches or local_recommendations

        with st.spinner("Generating explanation with Azure OpenAI..."):
            response = generate_recommendation_response(combined_request, recommendations, image_analysis)

        st.markdown(response)

        if transcript:
            st.info(f"Voice transcript: {transcript}")
        if image_analysis.get("caption") or image_analysis.get("tags"):
            st.write("Image signals")
            st.json(image_analysis)

        st.write("Ranked products")
        for item in local_recommendations:
            with st.container(border=True):
                cols = st.columns([0.24, 0.76])
                with cols[0]:
                    st.image(item["image_url"], use_container_width=True)
                with cols[1]:
                    st.markdown(f"**{item['name']}**")
                    st.write(item["description"])
                    st.write(
                        f"Price: ${item['price_aud']} AUD | "
                        f"Sustainability: {item['sustainability_score']}/10 | "
                        f"Confidence: {int(item['confidence'] * 100)}%"
                    )
    else:
        st.info("Add text, voice, or an image, then generate a recommendation.")

st.divider()
st.subheader("Dataset and architecture")
st.write(
    "Dataset: a curated fashion-product catalog with product metadata, image URLs, tags, "
    "occasion labels, season labels, prices, and sustainability scores. In production, this "
    "CSV is indexed in Azure AI Search and can be replaced by a retailer inventory feed."
)
st.code(
    "User text/voice/image -> Speech/Vision -> unified preference profile -> Search/ranker -> Azure OpenAI explanation -> recommendation",
    language="text",
)
