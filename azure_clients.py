from __future__ import annotations

import json
import os
import tempfile
import wave
from pathlib import Path
import time
from typing import Any

import requests


def is_configured(*names: str) -> bool:
    return all(os.getenv(name) for name in names)


def transcribe_audio(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Transcribe uploaded speech using Azure AI Speech."""
    if not is_configured("AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION"):
        return ""
    if suffix.lower() != ".wav":
        return (
            "[Voice upload received, but this demo currently sends only WAV audio directly to "
            "Azure AI Speech. Please upload a .wav file, ideally PCM 16-bit mono.]"
        )

    try:
        import azure.cognitiveservices.speech as speechsdk
    except ImportError:
        return (
            "[Voice upload received, but the Azure Speech SDK is not installed. "
            "Install `azure-cognitiveservices-speech` to enable voice transcription.]"
        )

    speech_config = speechsdk.SpeechConfig(
        subscription=os.environ["AZURE_SPEECH_KEY"].strip(),
        region=os.environ["AZURE_SPEECH_REGION"].strip(),
    )
    speech_config.speech_recognition_language = "en-AU"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
        temp_audio.write(audio_bytes)
        temp_path = temp_audio.name

    try:
        try:
            with wave.open(temp_path, "rb") as wav_file:
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
                frame_rate = wav_file.getframerate()
                if sample_width != 2 or channels not in (1, 2) or frame_rate < 8000:
                    return (
                        "[Voice upload received, but the WAV format is not suitable for Azure Speech. "
                        "Use PCM 16-bit WAV, mono or stereo, with a sample rate of at least 8000 Hz.]"
                    )
        except wave.Error:
            return (
                "[Voice upload received, but the file is not a valid WAV file. "
                "Please convert it to PCM 16-bit .wav and upload again.]"
            )

        audio_config = speechsdk.AudioConfig(filename=temp_path)
        recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
        result = recognizer.recognize_once_async().get()
        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return result.text
        return ""
    except RuntimeError as exc:
        return (
            "[Azure Speech could not read the uploaded audio. Use a PCM 16-bit .wav file and check "
            "that AZURE_SPEECH_KEY and AZURE_SPEECH_REGION are copied without extra spaces. "
            f"SDK error: {exc}]"
        )
    finally:
        _safe_unlink(temp_path)


def _safe_unlink(path: str) -> None:
    temp_path = Path(path)
    for _ in range(3):
        try:
            temp_path.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.2)


def analyze_image(image_bytes: bytes) -> dict[str, Any]:
    """Extract visual signals from an uploaded image using Azure AI Vision Image Analysis."""
    if not is_configured("AZURE_VISION_ENDPOINT", "AZURE_VISION_KEY"):
        return {"caption": "", "tags": [], "source": "local-fallback"}

    endpoint = os.environ["AZURE_VISION_ENDPOINT"].rstrip("/")
    url = f"{endpoint}/computervision/imageanalysis:analyze"
    params = {
        "api-version": "2024-02-01",
        "features": "caption,tags,denseCaptions",
        "language": "en",
    }
    headers = {
        "Ocp-Apim-Subscription-Key": os.environ["AZURE_VISION_KEY"],
        "Content-Type": "application/octet-stream",
    }
    response = requests.post(url, params=params, headers=headers, data=image_bytes, timeout=30)
    response.raise_for_status()
    payload = response.json()

    tags = [tag.get("name", "") for tag in payload.get("tagsResult", {}).get("values", [])]
    dense = [
        caption.get("text", "")
        for caption in payload.get("denseCaptionsResult", {}).get("values", [])
        if caption.get("text")
    ]
    return {
        "caption": payload.get("captionResult", {}).get("text", ""),
        "tags": tags[:12],
        "dense_captions": dense[:5],
        "source": "azure-ai-vision",
    }


def search_products(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Optional production retrieval using Azure AI Search."""
    if not is_configured("AZURE_SEARCH_ENDPOINT", "AZURE_SEARCH_KEY", "AZURE_SEARCH_INDEX"):
        return []

    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient

    client = SearchClient(
        endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
        index_name=os.environ["AZURE_SEARCH_INDEX"],
        credential=AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]),
    )
    results = client.search(
        search_text=query,
        top=top_k,
        query_type="semantic",
        semantic_configuration_name="fashion-semantic-config",
    )
    return [dict(result) for result in results]


def generate_recommendation_response(
    user_request: str,
    recommendations: list[dict[str, Any]],
    image_analysis: dict[str, Any] | None = None,
) -> str:
    """Use Azure OpenAI to produce a polished, evidence-based recommendation response."""
    if not is_configured("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"):
        return local_explanation(user_request, recommendations, image_analysis)

    try:
        from openai import AzureOpenAI
    except ImportError:
        return (
            "Azure OpenAI is configured, but the Python package `openai` is not installed in this "
            "environment. Showing the local recommendation explanation instead.\n\n"
            + local_explanation(user_request, recommendations, image_analysis)
        )

    client = AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
    )
    system_prompt = (
        "You are StyleWise, a concise multimodal fashion recommendation assistant. "
        "Use only the supplied product data. Explain why the top items fit the user's "
        "text, voice transcript, image cues, budget, occasion, season, and sustainability preference. "
        "Do not invent prices or product names."
    )
    user_prompt = {
        "user_request": user_request,
        "image_analysis": image_analysis or {},
        "ranked_recommendations": recommendations,
        "response_requirements": [
            "Start with the best recommendation.",
            "Give short reasons grounded in product attributes.",
            "Mention trade-offs such as budget or season fit.",
            "End with one smart follow-up question.",
        ],
    }
    try:
        completion = client.chat.completions.create(
            model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt, indent=2)},
            ],
            temperature=0.35,
            max_tokens=550,
        )
        return completion.choices[0].message.content or ""
    except Exception as exc:
        return (
            "Azure OpenAI returned an error, so I am showing the local fallback explanation. "
            "Check that `AZURE_OPENAI_ENDPOINT` points to the correct Azure OpenAI resource and "
            "`AZURE_OPENAI_DEPLOYMENT` exactly matches your model deployment name.\n\n"
            f"Azure error: {exc}\n\n"
            + local_explanation(user_request, recommendations, image_analysis)
        )


def local_explanation(
    user_request: str,
    recommendations: list[dict[str, Any]],
    image_analysis: dict[str, Any] | None = None,
) -> str:
    if not recommendations:
        return "I could not find a strong catalog match yet. Try adding an occasion, season, or budget."

    top = recommendations[0]
    visual_note = ""
    if image_analysis and image_analysis.get("caption"):
        visual_note = f" I also considered the uploaded image cue: {image_analysis['caption']}."

    lines = [
        f"Best match: {top.get('name', 'Recommended item')} (${top.get('price_aud', 'N/A')} AUD).",
        (
            "It fits because it is "
            f"{top.get('style', 'relevant')} {top.get('category', 'product')} "
            f"for {top.get('occasion', 'the requested')} use, with a "
            f"{top.get('sustainability_score', 'N/A')}/10 sustainability score.{visual_note}"
        ),
        "",
        "Other strong options:",
    ]
    for item in recommendations[1:4]:
        confidence = float(item.get("confidence", item.get("@search.score", 0.75)))
        if confidence > 1:
            confidence = min(confidence / 10, 1)
        lines.append(
            f"- {item.get('name', 'Recommended item')}: {item.get('description', 'Strong catalog match.')} "
            f"Confidence {int(confidence * 100)}%, ${item.get('price_aud', 'N/A')} AUD."
        )
    lines.append("")
    lines.append("Would you like the bot to optimise more for budget, formality, or sustainability?")
    return "\n".join(lines)
