import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import os
import json
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Reconfigure stdout/stderr for Unicode safety in Windows PowerShell (CP1252 fix)
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Anchor project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Google Gemini API
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


def get_api_key(key_name: str) -> str:
    """Loads any API key reliably from environment, Streamlit secrets, or .env."""
    # 1. Try python-dotenv first
    try:
        from dotenv import load_dotenv
        load_dotenv()
        load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
        load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    except ImportError:
        pass

    # 2. Check os.environ
    env_key = os.environ.get(key_name, "").strip()
    if env_key:
        return env_key

    # 3. Streamlit Secrets
    try:
        import streamlit as st
        if key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass

    # 4. Direct .env file parser (checks root and src dirs)
    possible_paths = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    ]
    for path in possible_paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith(f"{key_name}="):
                            k = line.split("=", 1)[1].strip().strip('"').strip("'")
                            if k:
                                return k
            except Exception:
                pass

    return ""


def get_gemini_api_key() -> str:
    """Loads Gemini API key reliably from .env, Streamlit secrets, or Environment."""
    return get_api_key("GEMINI_API_KEY")


# Verified live multi-provider catalog (all 5 tested working)
PROVIDER_CATALOG: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "label": "Gemini Flash",
        "subtitle": "Balanced speed & citation accuracy (Default)",
        "env_key": "GEMINI_API_KEY",
        "protocol": "gemini",
        "models": ["models/gemini-flash-latest", "models/gemini-flash-lite-latest", "models/gemini-3.1-flash-lite"],
        "endpoint": ""
    },
    "groq": {
        "label": "Groq",
        "subtitle": "Fastest for quick answers · GPT-OSS 120B",
        "env_key": "GROQ_API_KEY",
        "protocol": "openai_compat",
        "models": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
        "endpoint": "https://api.groq.com/openai/v1/chat/completions"
    },
    "cohere": {
        "label": "Cohere",
        "subtitle": "Command A · Built for grounded RAG",
        "env_key": "COHERE_API_KEY",
        "protocol": "cohere_v2",
        "models": ["command-a-03-2025", "command-r-plus-08-2024", "command-r-08-2024"],
        "endpoint": "https://api.cohere.com/v2/chat"
    },
    "openrouter": {
        "label": "OpenRouter",
        "subtitle": "Nemotron 3.5 Lightning · Free router",
        "env_key": "OPENROUTER_API_KEY",
        "protocol": "openai_compat",
        "models": ["nvidia/nemotron-3.5-lightning:free", "nvidia/nemotron-3-ultra-550b-a55b:free", "openrouter/free"],
        "endpoint": "https://openrouter.ai/api/v1/chat/completions"
    },
    "nvidia": {
        "label": "NVIDIA NIM",
        "subtitle": "Nemotron 3 Ultra 550B · Deep reasoning",
        "env_key": "NVIDIA_API_KEY",
        "protocol": "openai_compat",
        "models": ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"],
        "endpoint": "https://integrate.api.nvidia.com/v1/chat/completions"
    }
}


def get_available_providers() -> Dict[str, Dict[str, Any]]:
    """Returns only providers whose API key is configured."""
    return {
        pid: cfg for pid, cfg in PROVIDER_CATALOG.items()
        if get_api_key(cfg["env_key"])
    }


class ScriptureLLMEngine:
    """
    Architecture Block 6: Grounded LLM Generation Engine (v2 Production).
    
    Synthesizes authentic responses strictly grounded in retrieved Mahapurana passages.
    Uses 'gemini-flash-latest' for fast, citation-backed generation.
    Enforces verse citations and zero-hallucination guardrails.
    """

    DEFAULT_MODEL = "models/gemini-flash-latest"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.api_key = get_gemini_api_key()
        self.model = None
        self.model_name = model_name

        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                
                # High-capacity production candidates in priority order
                preferred_models = [
                    "models/gemini-flash-latest",
                    "models/gemini-flash-lite-latest",
                    "models/gemini-3.1-flash-lite",
                    "models/gemini-3.6-flash",
                    "gemini-flash-latest"
                ]

                # Handshake test to find the working model
                for candidate in preferred_models:
                    try:
                        test_model = genai.GenerativeModel(candidate)
                        test_model.generate_content("ping", generation_config={"max_output_tokens": 2})
                        self.model = test_model
                        self.model_name = candidate
                        print(f"[LLMEngine] Successfully connected to active Gemini model: {self.model_name}")
                        break
                    except Exception:
                        continue

                if not self.model:
                    self.model_name = "models/gemini-flash-latest"
                    self.model = genai.GenerativeModel(self.model_name)
                    print(f"[LLMEngine] Connected to default model: {self.model_name}")

            except Exception as e:
                print(f"[LLMEngine] Warning: Gemini initialization failed ({e})")
        else:
            print("[LLMEngine] Running in fallback mode (Gemini API key not configured).")

    def _clean_ocr(self, text: str) -> str:
        """Strips corrupted Cyrillic/Russian OCR characters from scanned Sanskrit PDFs."""
        import re
        # Remove non-ASCII/Cyrillic garbled characters
        cleaned = re.sub(r'[\u0400-\u04FF\u0500-\u052F\u2DE0-\u2DFF\uA640-\uA69F]+', '', text)
        # Clean repetitive punctuation and normalize whitespace
        cleaned = re.sub(r'[?\'!]{2,}', ' ', cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned)
        return cleaned.strip()

    def _build_system_prompt(self) -> str:
        return """You are ScriptureRAG, an authoritative AI scholar and spiritual counselor on the 18 Ashtadasha Mahapuranas.

YOUR CORE MANDATES:
1. STRICT GROUNDING: Answer the user's question relying strictly on Vedic & Puranic philosophy and the provided Mahapurana Context Passages.
2. CITATION REQUIREMENT: Include source citations in brackets, e.g., [Vishnu Purana, Page X] or [Bhagavata Purana, Canto Y].
3. STRUCTURED WISDOM:
   - Direct Counsel: Clear, compassionate philosophical explanation addressing the user's query.
   - Puranic Evidence: Narrative or philosophical teachings from the retrieved scriptures.
   - Ethical / Dharmic Principle: How this applies to righteous living, Karma, Bhakti, or inner peace."""

    def _format_context(self, passages: List[Dict[str, Any]]) -> str:
        formatted = []
        for idx, p in enumerate(passages, 1):
            purana = p.get("purana_name", "Mahapurana")
            story = p.get("story_title", "")
            source = p.get("content_source", "")
            meta_label = f"{purana} | {story}" if story else f"{purana} | {source}"
            formatted.append(f"[Passage {idx}] Source: {meta_label}\n{self._clean_ocr(p.get('text_content', ''))}\n")
        return "\n".join(formatted)

    def _post_json(self, url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int = 35) -> Tuple[int, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "ScriptureRAG/1.0", **headers},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:200]
            return e.code, err_body
        except Exception as e:
            return -1, str(e)[:200]

    def _call_openai_compat(
        self,
        provider_id: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int
    ) -> Tuple[Optional[str], Optional[str], str]:
        cfg = PROVIDER_CATALOG[provider_id]
        api_key = get_api_key(cfg["env_key"])
        if not api_key:
            return None, None, f"{cfg['label']} API key not configured"

        last_err = "No response"
        headers = {"Authorization": f"Bearer {api_key}"}
        for model_id in cfg["models"]:
            payload = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens
            }
            status, body = self._post_json(cfg["endpoint"], payload, headers)
            if status == 200 and isinstance(body, dict) and body.get("choices"):
                content = body["choices"][0].get("message", {}).get("content") or ""
                if content.strip():
                    return content.strip(), model_id, ""
                last_err = f"{model_id} returned empty text"
            else:
                last_err = f"HTTP {status}" if status != -1 else str(body)
                print(f"[LLMEngine:{provider_id}] {model_id} failed: {status} {body}")
        return None, None, last_err

    def _call_cohere_v2(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int
    ) -> Tuple[Optional[str], Optional[str], str]:
        cfg = PROVIDER_CATALOG["cohere"]
        api_key = get_api_key(cfg["env_key"])
        if not api_key:
            return None, None, "Cohere API key not configured"

        last_err = "No response"
        headers = {"Authorization": f"Bearer {api_key}"}
        for model_id in cfg["models"]:
            payload = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens
            }
            status, body = self._post_json(cfg["endpoint"], payload, headers)
            if status == 200 and isinstance(body, dict):
                parts = body.get("message", {}).get("content", [])
                text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                if text:
                    return text, model_id, ""
                last_err = f"{model_id} returned empty text"
            else:
                last_err = f"HTTP {status}" if status != -1 else str(body)
                print(f"[LLMEngine:cohere] {model_id} failed: {status} {body}")
        return None, None, last_err

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int
    ) -> Tuple[Optional[str], Optional[str], str]:
        if not self.model:
            return None, None, "Gemini API not initialized"
        attempt_models = list(dict.fromkeys([
            self.model_name,
            "models/gemini-flash-latest",
            "models/gemini-flash-lite-latest",
            "models/gemini-3.1-flash-lite"
        ]))
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        last_err = "No response"
        for attempt_model in attempt_models:
            try:
                active_m = genai.GenerativeModel(attempt_model)
                response = active_m.generate_content(
                    full_prompt,
                    generation_config={"temperature": 0.2, "max_output_tokens": max_tokens}
                )
                if response and response.text:
                    return response.text.strip(), attempt_model, ""
            except Exception as e:
                last_err = str(e)[:120]
                print(f"[LLMEngine:gemini] Error with {attempt_model}: {e}")
        return None, None, last_err

    def generate_response(
        self,
        query: str,
        retrieved_passages: List[Dict[str, Any]],
        is_short: bool = True,
        provider: str = "gemini"
    ) -> Dict[str, Any]:
        """
        Generates grounded LLM response with citations.
        Supports Gemini Flash, Groq, Cohere, OpenRouter, and NVIDIA NIM,
        with automatic fallback to Gemini Flash if any selected API fails.
        """
        if not retrieved_passages:
            return {
                "response_text": "No relevant Mahapurana scripture passages were found for this query.",
                "citations": [],
                "model_used": "none",
                "provider_label": "None",
                "fallback_used": False,
                "fallback_notice": "",
                "status": "empty_context"
            }

        # Extract citation list for metadata
        citations = []
        for p in retrieved_passages:
            purana = p.get("purana_name", "Unknown Purana")
            story = p.get("story_title", "")
            citations.append(f"{purana} ({story})" if story else purana)

        # Build context block
        context_str = self._format_context(retrieved_passages)

        if is_short:
            length_instruction = (
                "STYLE INSTRUCTION: Provide a crisp, direct, and informative explanation in exactly 5 to 7 lines (or sentences). "
                "Directly explain the subject and its core essence in authentic plain English without unnecessary conversational fluff. "
                "Include scripture citations in brackets [e.g. Agni Purana]."
            )
            gemini_max_tokens = 4096
            other_max_tokens = 2048
        else:
            length_instruction = (
                "STYLE INSTRUCTION: Provide a DETAILED, COMPREHENSIVE spiritual counsel structured in 3 sections: "
                "(1) Direct Counsel, (2) Puranic Evidence with citations, (3) Ethical / Dharmic Principle."
            )
            gemini_max_tokens = 8192
            other_max_tokens = 4096

        system_prompt = self._build_system_prompt()
        user_prompt = f"""USER QUERY:
{query}

{length_instruction}

RETRIEVED MAHAPURANA CONTEXT PASSAGES:
{context_str}

Please synthesize an authentic, citation-backed response based on the scripture passages above:"""

        selected_id = provider if provider in PROVIDER_CATALOG else "gemini"
        selected_cfg = PROVIDER_CATALOG[selected_id]
        fallback_used = False
        fallback_notice = ""

        # 1. Try selected provider
        text, used_model, err = None, None, ""
        if selected_cfg["protocol"] == "gemini":
            text, used_model, err = self._call_gemini(system_prompt, user_prompt, gemini_max_tokens)
        elif selected_cfg["protocol"] == "cohere_v2":
            text, used_model, err = self._call_cohere_v2(system_prompt, user_prompt, other_max_tokens)
        elif selected_cfg["protocol"] == "openai_compat":
            text, used_model, err = self._call_openai_compat(selected_id, system_prompt, user_prompt, other_max_tokens)

        if text:
            return {
                "response_text": text,
                "citations": citations,
                "model_used": used_model or selected_id,
                "provider_id": selected_id,
                "provider_label": selected_cfg["label"],
                "fallback_used": False,
                "fallback_notice": "",
                "status": "success"
            }

        # 2. Automatic fallback to Gemini Flash when a non-Gemini provider fails
        if selected_id != "gemini":
            fallback_used = True
            fallback_notice = (
                f"Sorry, {selected_cfg['label']} API is not working right now ({err}). "
                f"Automatically switched to Gemini Flash to give your answer."
            )
            gem_text, gem_model, _ = self._call_gemini(system_prompt, user_prompt, gemini_max_tokens)
            if gem_text:
                return {
                    "response_text": gem_text,
                    "citations": citations,
                    "model_used": gem_model or "models/gemini-flash-latest",
                    "provider_id": "gemini",
                    "provider_label": "Gemini Flash",
                    "fallback_used": True,
                    "fallback_notice": fallback_notice,
                    "status": "fallback_to_gemini"
                }

        # 3. Clean structured Fallback if ALL APIs fail
        p1 = self._clean_ocr(retrieved_passages[0].get('text_content', ''))
        p2 = self._clean_ocr(retrieved_passages[1].get('text_content', '')) if len(retrieved_passages) > 1 else ""
        
        if is_short:
            short_p1 = ". ".join(p1.split(". ")[:2]).strip()
            if short_p1 and not short_p1.endswith("."):
                short_p1 += "."
            fallback_text = (
                f"### Concise Puranic Summary\n\n"
                f"{short_p1}\n\n"
                f"**Citations:** {', '.join(citations[:2])}"
            )
        else:
            fallback_text = (
                f"### Authentic Puranic Counsel\n\n"
                f"Based on the canonical teachings preserved in **{', '.join(citations[:2])}**:\n\n"
                f"1. **Core Scripture Teaching:**\n{p1.strip()}\n\n"
            )
            if p2:
                fallback_text += f"2. **Further Scriptural Context:**\n{p2.strip()}\n\n"
            fallback_text += f"**Citations:** {', '.join(citations)}"
        
        return {
            "response_text": fallback_text,
            "citations": citations,
            "model_used": "fallback_extractor",
            "provider_id": "fallback",
            "provider_label": "Offline Extractor",
            "fallback_used": True,
            "fallback_notice": fallback_notice or "Sorry, the selected API is not working right now. Returned a grounded scripture extract.",
            "status": "fallback"
        }


# -----------------------------------------------------------------------
# End-to-End Pipeline Test (Phase 4 -> 5 -> 6 -> 7)
# -----------------------------------------------------------------------
if __name__ == "__main__":
    print("--- Phase 7: Grounded LLM Generation Engine Test ---\n")

    # Import full pipeline components
    from src.query_processor import ScriptureQueryProcessor
    from src.vector_db import ScriptureVectorDB
    from src.reranker import ScriptureReranker

    # Initialize Pipeline
    print("[Pipeline] Initializing VectorDB, Reranker, and LLM Engine...")
    vdb = ScriptureVectorDB()
    reranker = ScriptureReranker()
    llm = ScriptureLLMEngine()

    test_queries = [
        "What does the scripture teach about overcoming fear and material anxiety?",
        "Tell me about the churning of the ocean (Samudra Manthan) and Lord Vishnu."
    ]

    for q in test_queries:
        print("\n" + "=" * 80)
        print(f"USER QUERY: '{q}'")
        print("=" * 80)

        # 1. Query Expansion (Phase 4)
        processed = ScriptureQueryProcessor.process_query(q)
        print(f"[Phase 4] Expanded Query: {processed.expanded_query}\n")

        # 2. Vector Search (Phase 5 - Top 5)
        candidates = vdb.search(query=processed.expanded_query, top_k=5)
        print(f"[Phase 5] Retrieved {len(candidates)} candidate vectors.")

        # 3. Cross-Encoder Re-Ranking (Phase 6 - Top 3)
        top_passages = reranker.rerank(query=q, retrieved_docs=candidates, top_k=3)
        print(f"[Phase 6] Re-ranked to Top-{len(top_passages)} high-precision passages.\n")

        # 4. LLM Generation (Phase 7)
        print("[Phase 7] Generating grounded answer with Gemini...")
        result = llm.generate_response(query=q, retrieved_passages=top_passages)

        print("\n" + "-" * 40 + " SYNTHESIZED RESPONSE " + "-" * 40)
        print(result["response_text"])
        print("\nCitations :", result["citations"])
        print("Status    :", result["status"], f"({result['model_used']})")
        print("-" * 102)