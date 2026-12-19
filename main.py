import base64
import io
import json
import math
import os
import re
import sys
import time
import random
import requests
from datetime import datetime
from dotenv import load_dotenv
import cloudinary
import cloudinary.uploader
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# Load environment variables (local dev only; in CI values come from GitHub Secrets)
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GRAPH_API_VERSION = "v22.0"
BASE_URL = f"https://graph.facebook.com/{GRAPH_API_VERSION}"
IG_GRAPH_URL = f"https://graph.instagram.com/{GRAPH_API_VERSION}"
HTTP_TIMEOUT = 60

GEMINI_MODEL_CHAIN = (
    "models/gemini-3.5-flash",
    "models/gemini-2.5-flash",
    "models/gemini-2.0-flash",
    "models/gemini-flash-latest",
    "models/gemini-flash-lite-latest",
)

_SECRET_ENV_KEYS = (
    "IG_ACCESS_TOKEN",
    "IG_USER_TOKEN",
    "FB_APP_SECRET",
    "GOOGLE_API_KEY",
    "IZAZ246_GEM_API_KEY",
    "DEVIZZIE_GEM_API_KEY",
    "PIXABAY_API_KEY",
    "UNSPLASH_ACCESS_KEY",
    "PEXELS_API_KEY",
    "CLOUDINARY_API_SECRET",
)


def _get_gemini_api_keys() -> list:
    keys = []
    for k in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "IZAZ246_GEM_API_KEY", "DEVIZZIE_GEM_API_KEY"):
        v = (os.getenv(k) or "").strip()
        if v and v not in keys:
            keys.append(v)
    return keys

cloudinary.config(
    cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
    api_key=os.getenv("CLOUDINARY_API_KEY"),
    api_secret=os.getenv("CLOUDINARY_API_SECRET")
)

# Instagram Graph API credentials
ACCESS_TOKEN = (os.getenv("IG_ACCESS_TOKEN") or "").strip()  # Permanent System User / Page token (or IG token)
IG_USER_ID = (os.getenv("IG_USER_ID") or "").strip()        # Numeric Instagram Business/Creator Account ID


def _redact_secrets(text: str, extra: tuple[str, ...] = ()) -> str:
    """Mask configured secret values before printing errors or logs."""
    out = str(text or "")
    candidates = [os.getenv(k, "") for k in _SECRET_ENV_KEYS] + [ACCESS_TOKEN or "", *extra]
    for sec in candidates:
        s = str(sec or "").strip()
        if len(s) >= 6 and s in out:
            out = out.replace(s, "***")
    return out


def _meta_base_url_for_token(token: str) -> str:
    """Use graph.instagram.com for Instagram-Login tokens (IG...) and graph.facebook.com otherwise."""
    return IG_GRAPH_URL if str(token or "").strip().startswith("IG") else BASE_URL


def _encode_image_for_gemini(image_path: str, max_side: int = 1152, quality: int = 84) -> str:
    """Load an image, downscale smoothly to max_side, and return base64-encoded JPEG string."""
    img = Image.open(image_path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _strip_json_fences(raw_text: str) -> str:
    cleaned = str(raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class SystemMessage:
    def __init__(self, content: str):
        self.content = content


class HumanMessage:
    def __init__(self, content: str):
        self.content = content


class _GeminiResponse:
    def __init__(self, content: str, model_used: str = ""):
        self.content = content
        self.model_used = model_used


class ChatGoogleGenerativeAI:
    def __init__(self, model: str = GEMINI_MODEL_CHAIN[0], temperature: float = 0.7):
        self.model = model if model.startswith("models/") else f"models/{model}"
        self.temperature = temperature

    def invoke(
        self,
        messages: list,
        *,
        image_paths: list = None,
        response_mime_type: str = "",
        max_image_side: int = 1152,
    ) -> _GeminiResponse:
        api_keys = _get_gemini_api_keys()
        if not api_keys:
            raise ValueError("GOOGLE_API_KEY environment variable is not set.")
        sys_parts = [m.content for m in messages if isinstance(m, SystemMessage)]
        user_parts = [m.content for m in messages if not isinstance(m, SystemMessage)]
        content_parts: list = [{"text": "\n\n".join(user_parts)}]
        for img_path in (image_paths or []):
            if img_path and os.path.exists(img_path):
                b64 = _encode_image_for_gemini(img_path, max_side=max_image_side)
                content_parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})

        gen_cfg: dict = {"temperature": self.temperature}
        if response_mime_type:
            gen_cfg["responseMimeType"] = response_mime_type
        payload: dict = {
            "contents": [{"role": "user", "parts": content_parts}],
            "generationConfig": gen_cfg,
        }
        if sys_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(sys_parts)}]}

        candidates = list(dict.fromkeys([self.model, *GEMINI_MODEL_CHAIN]))
        last_resp = None
        last_exc = None
        for api_key in api_keys:
            headers = {"x-goog-api-key": api_key}
            for candidate_model in candidates:
                url = f"https://generativelanguage.googleapis.com/v1beta/{candidate_model}:generateContent"
                try:
                    resp = requests.post(url, headers=headers, json=payload, timeout=HTTP_TIMEOUT)
                    last_resp = resp
                    if resp.status_code in (401, 403):
                        print(f"ℹ️ Gemini key returned HTTP {resp.status_code}; trying fallback key...")
                        break
                    if resp.status_code in (400, 404, 429, 500, 503, 504):
                        print(f"ℹ️ Gemini model {candidate_model} returned HTTP {resp.status_code}; trying fallback...")
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    parts = data["candidates"][0]["content"].get("parts", [])
                    non_thought = "".join(
                        p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought") and p.get("text")
                    ).strip()
                    text = non_thought or str(parts[0].get("text", "")).strip()
                    if not text:
                        raise ValueError("Empty response text from Gemini")
                    return _GeminiResponse(text, model_used=candidate_model)
                except Exception as exc:
                    last_exc = exc
                    print(f"ℹ️ Gemini model {candidate_model} failed ({_redact_secrets(str(exc))[:140]}); trying fallback...")
        if last_resp is not None:
            raise RuntimeError(
                f"All Gemini models failed (last HTTP {last_resp.status_code}: {_redact_secrets(last_resp.text[:220])})"
            )
        raise RuntimeError(f"All Gemini models failed: {_redact_secrets(str(last_exc))}")


# Initialize upgraded multimodal Gemini model (with automatic fallback chain)
llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL_CHAIN[0],
    temperature=0.65,
)


# List of popular plants (unambiguous botanical names so stock APIs never return spiders, pans, or fruit!)
PLANT_LIST = [
    "Monstera deliciosa", "Fiddle Leaf Fig", "Snake Plant", "Peace Lily",
    "Spider Plant", "ZZ Plant", "Pothos Plant", "Rubber Plant",
    "Philodendron", "Echeveria Succulent", "Aloe Vera",
    "Chinese Evergreen", "Dieffenbachia", "Boston Fern", "Areca Palm",
    "Bamboo Palm", "Dracaena Marginata", "Calathea", "Croton Plant",
    "Jade Plant", "English Ivy", "Anthurium", "Kalanchoe",
    "Begonia", "Cast Iron Plant", "Prayer Plant", "Schefflera",
    "Asparagus Fern", "Peperomia", "Aglaonema", "Hoya Plant",
    "String of Pearls", "String of Hearts", "Oxalis Plant", "Air Plant Tillandsia",
    "Moth Orchid", "Nerve Plant", "Lucky Bamboo", "Money Plant",
    "Indoor Cactus", "Swiss Cheese Plant", "Tropical Pitcher Plant",
    "African Violet", "Parlor Palm", "Maidenhair Fern",
    "Silver Satin Pothos", "Echeveria", "Yucca Plant", "Sansevieria Cylindrica",
    "Variegated Monstera", "Alocasia Polly", "Raven ZZ Plant", "Fatsia Japonica",
    "Lipstick Plant", "Dischidia", "Tradescantia", "Dwarf Banana Plant",
    "Elephant Ear Plant", "Tillandsia Xerographica", "Staghorn Fern",
    "Homalomena", "Caladium", "Epipremnum Cebu Blue", "Philodendron Pink Princess",
    "Philodendron Gloriosum", "Philodendron Melanochrysum",
    "Monstera Adansonii", "Syngonium", "Senecio Succulent", "Bat Flower Plant",
    "Bonsai Tree", "Lithops Living Stones", "Maranta Red Prayer Plant",
    "Coleus", "Dumb Cane Plant", "Mimosa Pudica Sensitive Plant",
    "String of Dolphins", "String of Bananas", "Senecio Rowleyanus",
    "Rhipsalis", "Velvet Philodendron", "Scindapsus Pictus", "Pilea Peperomioides",
    "Pilea Moon Valley", "Aeschynanthus", "Nephrolepis exaltata", "Aralia Plant",
    "Clusia Rosea", "Zebra Plant", "Moon Cactus", "Bromeliad", "Torch Ginger",
    "Sago Palm", "Kentia Palm", "Lady Palm", "Norfolk Island Pine",
    "Ponytail Palm", "Umbrella Tree Plant", "Norfolk Pine", "Bird’s Nest Fern",
    "Bleeding Heart Flower", "Coral Cactus", "Creeping Jenny", "Crown of Thorns",
    "Desert Rose Plant", "Fatshedera", "Flamingo Flower", "Foxtail Fern",
    "Friendship Plant", "Ghost Plant Succulent", "Gloxinia", "Golden Barrel Cactus",
    "Golden Pothos", "Hardy Hibiscus", "Hibiscus Flower", "Ice Plant Succulent",
    "Indian Laurel Fig", "Kangaroo Paw Plant", "Kangaroo Vine", "Kumquat Tree",
    "Mexican Feather Grass", "Mexican Snowball Succulent", "Night Blooming Jasmine",
    "Oleander", "Panda Plant", "Passion Flower", "Persian Shield Plant",
    "Red Edged Dracaena", "Rosary Vine", "Royal Poinciana",
    "Sacred Lotus", "Sweetheart Hoya", "Ti Plant", "Traveler’s Palm",
    "Trumpet Vine", "Vinca Flower", "Watermelon Peperomia", "Weeping Fig",
    "White Bird of Paradise", "White Jasmine", "Wild Ginger", "Wisteria"
]

HOOK_LIST = [
    "Photosynthesizing my way through life ☀️🌿",
    "Living that chlorophyll dream 💚",
    "Thorns and all, still beautiful 🌵✨",
    "Leaf goals, am I right? 🍃😎",
    "Branching into new vibes 🌱🎉",
    "Got that foliage flex on point 🌿💪",
    "Sprouting good energy only 🌱⚡",
    "Rooted in positivity 🌳🌟",
    "Succ-cess looks succulent 🌵😉",
    "Stalk market soaring 📈🌿",
    "Hanging out with my leafy crew 🍃👯",
    "Leaf it to me to brighten your feed 🌿📸",
    "Just here, chlorophyll-ing out 😌🌱",
    "Plant parenthood level: expert 🪴🏆",
    "Water you waiting for? 🌊🌵",
    "Sow it goes 🌱✨",
    "Feeling unbe-leaf-ably good today 🍃😄",
    "Let’s stick together, like vines 🌿🤝",
    "Growing through what I'm going through 🌱💚",
    "Feeling frond-tastic 🌴😎",
    "Every day is a fresh bloom 🌸🌞",
    "Planting dreams and watching them grow 🌱🌟",
    "Vibing at my own photosynthesis frequency 🌞🍃",
    "Moss definitely having a great day 🌿😉",
    "Flourishing like a wildflower 🌼🌻",
    "Still blooming, even in the shade 🌸🌙",
    "Rooting for you always 🌱🙌",
    "Stay wild, plant child 🌿🌼",
    "Turn over a new leaf 🍃🔄",
    "Life's better with a little dirt under your nails 🌱👐",
    "From tiny seeds grow mighty trees 🌳✨",
    "I'm kind of a big dill 🌿🥒",
    "Taking life one bloom at a time 🌸🛤️",
    "Sprouting smiles everywhere I go 🌱😊",
    "Deep roots, strong vibes 🌳⚡",
    "Lettuce turnip the beet 🌱🎶",
    "Potted and thriving 🪴💥",
    "Photosynthesizing my way through the chaos ☀️🌿",
    "Aloe you vera much 🌵💚",
    "Grow through what you go through 🌱💪",
    "More plant, less rant 🌿😌",
    "Living la vida leaf-a 🍃🎶",
    "Succulent state of mind 🌵🧠",
    "Feeling rooted yet reaching for the stars 🌳⭐",
    "Daisy if you do, daisy if you don't 🌼😉",
    "Just a plant trying to photosynthesize its dreams ☀️🌱",
    "Keep calm and grow on 🌿🧘",
    "Sunshine mixed with a little bit of chlorophyll 🌞🍃",
    "Can't stop, won't stop sprouting 🌱💥",
    "Thriving on sunlight and good vibes 🌞🌿",
    "Bloom where you're wildly planted 🌸🌾",
    "Petal to the metal 🌼🚗",
    "Stayin’ sharp like a cactus 🌵⚡",
    "My soil is rich in good energy 🌱✨",
    "Grew it myself, no cap 🧢🌿",
    "This is my plant era 🌱💚",
    "Photosynthesize first, ask questions later 🍃🕶️",
    "Nature's influencer 🌿📱",
    "Budding with excitement 🌱🎉",
    "Making waves in the watering can 🌊🪴",
    "Brb, cultivating my best self 🌱💫",
    "My roots run deep and so do my vibes 🌳✨",
    "Succ it up, buttercup 🌵🌼",
    "In full bloom and feeling it 🌸🔥",
    "Just another day thriving in the jungle 🌴🏝️",
    "Gotta risk it for the biscuit... or the bloom 🌸😉",
    "Living life on the vine 🌿🎢",
    "A little dirt never hurt 🌱👐",
    "Manifesting leafy dreams 🌿🔮",
    "Sprouting joy wherever I grow 🌱😊",
    "Lost in the foliage and loving it 🌿🌀",
    "Sun-chasing and thriving 🌞🍃",
    "Don't stop be-leafing 🌿🎶",
    "Feeling plantastic today 🌱😄",
    "Proud plant parent flex 🪴💪",
    "Natural-born grower 🌱👑",
    "Turning my living room into a jungle one plant at a time 🌴🏡",
    "More blooms, less gloom 🌸😎",
    "Seed by seed, dream by dream 🌱✨",
    "My aesthetic: cozy chaos but make it leafy 🍃🛋️"
]


BANNED_IMAGE_KEYWORDS = {
    "illustration", "vector", "drawing", "artificial", "render", "3d", "toy",
    "fake", "plastic", "vessel", "cartoon", "clipart", "logo", "text", "watermark",
    "mockup", "frame mockup", "collage", "infographic", "banner", "quote", "meme",
    "sale", "poster", "seamless", "pattern", "wallpaper text", "silhouette",
    "dead", "wilted", "withered", "dried", "brown leaf", "disease", "pesticide",
    "bug", "insect", "arachnid", "selfie", "laptop", "computer", "office desk",
    "keyboard", "smartphone", "phone screen", "wedding dress", "empty pot",
    "cutout", "isolated on white", "white background", "studio cutout",
}
PLANT_KEYWORDS = {
    "plant", "leaf", "leaves", "foliage", "greenery", "houseplant", "flora",
    "indoor", "pot", "potted", "planter", "botanical", "succulent", "fern", "cactus",
    "flower", "bloom", "blossom", "petal", "orchid", "palm", "bonsai", "ivy", "vine",
    "lily", "lotus", "hibiscus", "jasmine", "wisteria", "monstera", "philodendron",
    "calathea", "alocasia", "pothos", "peperomia", "hoya", "begonia", "anthurium",
    "aloe", "eucalyptus", "greenhouse", "terracotta", "garden", "tropical", "stem",
}
AESTHETIC_BONUS_KEYWORDS = {
    "sunlight", "sunbeam", "golden hour", "morning light", "window", "minimalist",
    "aesthetic", "monstera", "living room", "ceramic", "terracotta", "dew",
    "water drop", "close up", "macro", "bokeh", "shadow", "lush", "botanical",
    "variegated", "velvet", "greenhouse", "conservatory", "jungle", "blooming",
}
_SOURCE_QUALITY_BONUS = {
    "unsplash": 10.0,
    "pexels": 9.0,
    "pixabay": 4.0,
    "inaturalist": 2.0,
}
_STOP_PLANT_WORDS = {"plant", "indoor", "flower", "tree", "leaf", "dwarf", "wild", "living"}


def _is_valid_plant_metadata(text: str) -> bool:
    lower = (text or "").lower()
    if any(bad in lower for bad in BANNED_IMAGE_KEYWORDS):
        return False
    if not lower.strip():
        return True
    return any(good in lower for good in PLANT_KEYWORDS)


def _species_match_bonus(desc: str, plant_name: str) -> float:
    """Reward candidates whose title/alt/tags explicitly match the requested plant species."""
    if not desc or not plant_name:
        return 0.0
    desc_low = desc.lower()
    if plant_name.lower() in desc_low:
        return 18.0
    tokens = [
        t for t in re.findall(r"[a-z]{3,}", plant_name.lower())
        if t not in _STOP_PLANT_WORDS
    ]
    if not tokens:
        return 0.0
    hits = sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}", desc_low))
    return min(hits * 7.0, 16.0)


def score_image_candidate(cand: dict, plant_name: str = "") -> float:
    """
    Balanced zero-download heuristic score prioritizing:
    1. Instagram 4:5 portrait aspect ratio (height/width ~ 1.25)
    2. High resolution (>= 1080px wide)
    3. Log-scaled social proof (prevents generic high-download Pixabay photos burying Unsplash/Pexels)
    4. Editorial source quality + species relevance + aesthetic lighting keywords
    """
    w = cand.get("width") or 1000
    h = cand.get("height") or 1250
    ratio = h / max(w, 1)

    # Best score near 1.25 (4:5 portrait); penalize landscape (< 0.95) and extreme tall strips (> 2.1)
    if ratio < 0.95:
        aspect_score = -25.0
    elif ratio > 2.1:
        aspect_score = max(0.0, 18.0 - (ratio - 2.1) * 15.0)
    else:
        aspect_score = max(0.0, 35.0 - abs(ratio - 1.25) * 28.0)

    min_dim = min(w, h)
    res_score = min(min_dim / 1080.0, 1.5) * 20.0
    if min_dim < 750:
        res_score -= 18.0

    likes = max(0, cand.get("likes") or 0)
    popularity_score = min(math.log1p(likes) * 3.6, 26.0)

    src = str(cand.get("source") or "").lower()
    source_score = _SOURCE_QUALITY_BONUS.get(src, 0.0)

    desc = (cand.get("description") or "").lower()
    aesthetic_hits = sum(1 for kw in AESTHETIC_BONUS_KEYWORDS if kw in desc)
    keyword_score = min(aesthetic_hits * 3.5, 16.0)
    species_score = _species_match_bonus(desc, plant_name)

    return aspect_score + res_score + popularity_score + source_score + keyword_score + species_score


def fetch_unsplash_candidates(search_term: str, per_page: int = 30) -> list:
    key = (os.getenv("UNSPLASH_ACCESS_KEY") or "").strip()
    if not key:
        return []
    headers = {"Authorization": f"Client-ID {key}", "Accept-Version": "v1"}
    params = {
        "query": search_term,
        "per_page": per_page,
        "orientation": "portrait",
        "content_filter": "high",
        "order_by": "relevant",
    }
    try:
        resp = requests.get("https://api.unsplash.com/search/photos", headers=headers, params=params, timeout=15)
        if resp.status_code != 200:
            return []
        out = []
        for img in resp.json().get("results", []):
            urls = img.get("urls") or {}
            raw_u = urls.get("raw")
            if raw_u:
                sep = "&" if "?" in raw_u else "?"
                url_hd = f"{raw_u}{sep}w=1600&q=90&auto=format&fit=max"
            else:
                url_hd = urls.get("regular") or urls.get("full")
            if not url_hd or is_duplicate_image(url_hd):
                continue
            alt = img.get("alt_description") or ""
            desc = img.get("description") or ""
            tags_text = " ".join(t["title"] for t in img.get("tags", []) if isinstance(t, dict) and "title" in t)
            meta = f"{alt} {desc} {tags_text}"
            if not _is_valid_plant_metadata(meta):
                continue
            pid = f"unsplash-{img.get('id')}" if img.get("id") else extract_image_id(url_hd)
            if is_duplicate_image(pid):
                continue
            out.append({
                "url": url_hd,
                "history_id": pid,
                "width": img.get("width") or 1080,
                "height": img.get("height") or 1350,
                "likes": img.get("likes") or 0,
                "description": meta,
                "source": "unsplash",
            })
        return out
    except Exception as e:
        print(f"⚠️ Unsplash error: {_redact_secrets(str(e))}")
        return []


def fetch_pexels_candidates(search_term: str, per_page: int = 30) -> list:
    key = (os.getenv("PEXELS_API_KEY") or "").strip()
    if not key:
        return []
    headers = {"Authorization": key}
    params = {"query": search_term, "orientation": "portrait", "size": "large", "per_page": per_page}
    try:
        resp = requests.get("https://api.pexels.com/v1/search", headers=headers, params=params, timeout=15)
        if resp.status_code != 200:
            return []
        out = []
        for idx, photo in enumerate(resp.json().get("photos", [])):
            src = photo.get("src") or {}
            url_hd = src.get("large2x") or src.get("original")
            if not url_hd or is_duplicate_image(url_hd):
                continue
            desc = photo.get("alt") or ""
            if not _is_valid_plant_metadata(desc):
                continue
            # Preserve Pexels editorial relevance rank with synthetic engagement weight
            est_likes = max(60, 400 - idx * 14)
            out.append({
                "url": url_hd,
                "width": photo.get("width") or 1080,
                "height": photo.get("height") or 1350,
                "likes": est_likes,
                "description": desc,
                "source": "pexels",
            })
        return out
    except Exception as e:
        print(f"⚠️ Pexels error: {_redact_secrets(str(e))}")
        return []


def fetch_pixabay_candidates(search_term: str, per_page: int = 30) -> list:
    key = (os.getenv("PIXABAY_API_KEY") or "").strip()
    if not key:
        return []
    params = {
        "key": key,
        "q": search_term,
        "image_type": "photo",
        "orientation": "vertical",
        "min_width": 800,
        "min_height": 900,
        "editors_choice": "false",
        "safesearch": "true",
        "per_page": per_page,
    }
    try:
        resp = requests.get("https://pixabay.com/api/", params=params, timeout=15)
        if resp.status_code != 200:
            return []
        out = []
        for hit in resp.json().get("hits", []):
            url_hd = hit.get("fullHDURL") or hit.get("largeImageURL")
            if not url_hd:
                continue
            pid = f"pixabay-{hit.get('id')}"
            if is_duplicate_image(pid):
                continue
            tags = hit.get("tags") or ""
            if not _is_valid_plant_metadata(tags):
                continue
            likes = (hit.get("likes") or 0) + (hit.get("downloads") or 0) // 100
            out.append({
                "url": url_hd,
                "history_id": pid,
                "width": hit.get("imageWidth") or 1080,
                "height": hit.get("imageHeight") or 1350,
                "likes": likes,
                "description": tags,
                "source": "pixabay",
            })
        return out
    except Exception as e:
        print(f"⚠️ Pixabay error: {_redact_secrets(str(e))}")
        return []


def fetch_inaturalist_candidates(plant_name: str, per_page: int = 12) -> list:
    """
    Free CC0/CC-BY research-grade botanical photography from iNaturalist API (no key required).
    Great for rare plants not found in stock libraries.
    """
    params = {
        "q": plant_name,
        "quality_grade": "research",
        "photos": "true",
        "photo_license": "cc0,cc-by",
        "order_by": "votes",
        "per_page": per_page,
    }
    try:
        resp = requests.get("https://api.inaturalist.org/v1/observations", params=params, timeout=15)
        if resp.status_code != 200:
            return []
        out = []
        for obs in resp.json().get("results", []):
            for photo in obs.get("photos", [])[:1]:
                raw_url = photo.get("url") or ""
                if not raw_url:
                    continue
                large_url = raw_url.replace("square.", "large.").replace("medium.", "large.")
                pid = f"inat-{photo.get('id')}"
                if is_duplicate_image(pid):
                    continue
                dims = photo.get("original_dimensions") or {}
                out.append({
                    "url": large_url,
                    "history_id": pid,
                    "width": dims.get("width") or 1024,
                    "height": dims.get("height") or 1280,
                    "likes": (obs.get("faves_count") or 0) * 15,
                    "description": f"{plant_name} botanical leaf plant",
                    "source": "inaturalist",
                })
        return out
    except Exception as e:
        print(f"⚠️ iNaturalist error: {_redact_secrets(str(e))}")
        return []


def _build_diverse_shortlist(candidates: list, limit: int = 9) -> list:
    """Select a source-diverse shortlist (Unsplash + Pexels + Pixabay + iNaturalist) so one source never dominates."""
    quotas = (("unsplash", 4), ("pexels", 3), ("pixabay", 2), ("inaturalist", 1))
    ranked = sorted(candidates, key=lambda c: c.get("score", 0.0), reverse=True)
    picked = []
    picked_ids = set()
    for src, quota in quotas:
        count = 0
        for c in ranked:
            if c.get("source") == src and c.get("history_id") not in picked_ids:
                picked.append(c)
                picked_ids.add(c.get("history_id"))
                count += 1
                if count >= quota or len(picked) >= limit:
                    break
        if len(picked) >= limit:
            break
    for c in ranked:
        if len(picked) >= limit:
            break
        if c.get("history_id") not in picked_ids:
            picked.append(c)
            picked_ids.add(c.get("history_id"))
    return picked


def score_image_technical_quality(image_path: str) -> tuple:
    """
    Bokeh-friendly OpenCV quality analyzer returning (passed, tech_score_0_100, metrics).
    Evaluates center subject sharpness (so creamy shallow-DOF bokeh backgrounds are rewarded,
    not rejected!), resolution, dynamic range, white-cutout detection, and botanical color richness.
    """
    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0, {"reason": "unreadable"}
    h, w = img.shape[:2]
    min_dim = min(w, h)
    if min_dim < 720:
        return False, 0.0, {"reason": f"low_res({w}x{h})"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    if mean_luma < 36.0 or mean_luma > 228.0:
        return False, 0.0, {"reason": f"bad_exposure(luma={mean_luma:.1f})"}

    dark_clip = float(np.mean(gray < 10))
    white_clip = float(np.mean(gray > 247))
    if dark_clip > 0.22 or white_clip > 0.28:
        return False, 0.0, {"reason": f"clipped(dark={dark_clip:.2f},white={white_clip:.2f})"}

    # Reject sterile white-background e-commerce cutouts
    border_px = np.concatenate([
        gray[: max(4, h // 15), :].ravel(),
        gray[-max(4, h // 15) :, :].ravel(),
        gray[:, : max(4, w // 15)].ravel(),
        gray[:, -max(4, w // 15) :].ravel(),
    ])
    white_border_ratio = float(np.mean(border_px > 245))
    if white_border_ratio > 0.52:
        return False, 0.0, {"reason": f"white_cutout(border={white_border_ratio:.2f})"}

    # Normalize to 900px long side so Laplacian variance is comparable across 1080p vs 4K photos
    scale = 900.0 / max(w, h, 1)
    gray_n = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    nh, nw = gray_n.shape[:2]
    y0, y1 = int(nh * 0.20), int(nh * 0.80)
    x0, x1 = int(nw * 0.20), int(nw * 0.80)
    center_sharp = float(cv2.Laplacian(gray_n[y0:y1, x0:x1], cv2.CV_64F).var())
    full_sharp = float(cv2.Laplacian(gray_n, cv2.CV_64F).var())
    eff_sharp = max(center_sharp, full_sharp)
    if eff_sharp < 28.0:
        return False, 0.0, {"reason": f"blurry(center={center_sharp:.1f},full={full_sharp:.1f})"}

    p05, p95 = float(np.percentile(gray, 5)), float(np.percentile(gray, 95))
    dyn_range = p95 - p05
    if dyn_range < 55.0:
        return False, 0.0, {"reason": f"flat_contrast(dr={dyn_range:.1f})"}

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mean_sat = float(np.mean(sat))
    green_ratio = float(np.mean((hue >= 28) & (hue <= 96) & (sat >= 30) & (val >= 28)))
    floral_ratio = float(np.mean(((hue <= 22) | (hue >= 130)) & (sat >= 45) & (val >= 45)))
    botanical_ratio = min(1.0, green_ratio + floral_ratio)

    # Composite 0..100 technical score
    sharp_pts = min(math.log1p(eff_sharp) / math.log1p(450.0), 1.0) * 30.0
    bokeh_ratio = center_sharp / max(full_sharp, 1.0)
    bokeh_pts = min(max(bokeh_ratio - 0.9, 0.0) * 14.0, 12.0)
    dr_pts = min(max(dyn_range - 55.0, 0.0) / 145.0, 1.0) * 20.0
    exp_pts = max(0.0, 14.0 - abs(mean_luma - 122.0) * 0.16)
    color_pts = min(botanical_ratio / 0.45, 1.0) * 16.0 + (4.0 if 38.0 <= mean_sat <= 155.0 else 0.0)
    res_pts = min(min_dim / 1200.0, 1.0) * 8.0
    tech_score = round(sharp_pts + bokeh_pts + dr_pts + exp_pts + color_pts + res_pts, 1)

    metrics = {
        "dims": f"{w}x{h}",
        "luma": round(mean_luma, 1),
        "dr": round(dyn_range, 1),
        "center_sharp": round(center_sharp, 1),
        "bokeh_ratio": round(bokeh_ratio, 2),
        "botanical_pct": round(botanical_ratio * 100.0, 1),
    }
    return True, tech_score, metrics


def check_image_aesthetics(image_path: str) -> bool:
    """Backwards-compatible boolean OpenCV aesthetic quality gate."""
    passed, _, _ = score_image_technical_quality(image_path)
    return passed


def build_numbered_contact_sheet(
    image_paths: list,
    out_path: str,
    tile_w: int = 384,
    tile_h: int = 480,
) -> str:
    """Compose up to 6 vertical 4:5 candidate photos into one crisp numbered 3x2 JPEG contact sheet."""
    n = min(len(image_paths), 6)
    cols = 3 if n >= 3 else max(1, n)
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for idx, path in enumerate(image_paths[:n]):
        r, c = divmod(idx, cols)
        try:
            im = Image.open(path).convert("RGB")
            iw, ih = im.size
            target_r = tile_w / float(tile_h)
            if (iw / max(ih, 1)) > target_r:
                nw = int(ih * target_r)
                x0 = (iw - nw) // 2
                im = im.crop((x0, 0, x0 + nw, ih))
            else:
                nh = int(iw / target_r)
                y0 = (ih - nh) // 2
                im = im.crop((0, y0, iw, y0 + nh))
            im = im.resize((tile_w, tile_h), Image.LANCZOS)
        except Exception:
            im = Image.new("RGB", (tile_w, tile_h), (40, 40, 40))
        ox, oy = c * tile_w, r * tile_h
        sheet.paste(im, (ox, oy))
        draw.rectangle([ox + 10, oy + 10, ox + 76, oy + 56], fill=(0, 0, 0), outline=(255, 220, 70), width=3)
        try:
            draw.text((ox + 22, oy + 18), f"#{idx + 1}", fill=(255, 230, 90), font_size=26)
        except TypeError:
            draw.text((ox + 28, oy + 24), f"#{idx + 1}", fill=(255, 230, 90))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=85, optimize=True)
    return out_path


def pick_best_image_with_vision(
    candidates: list,
    plant_name: str,
    output_dir: str = "output",
) -> dict:
    """
    Use Gemini Vision as an editorial Instagram botanical art director to judge up to 6
    side-by-side candidates on a numbered contact sheet in a single API call.
    Returns dict with keys: winner_idx (0-based or None), composite_score, visual_wow,
    detected_plant_name, visual_notes, model_used, reason.
    """
    if not candidates or not _get_gemini_api_keys():
        return {}
    shortlist = candidates[:6]
    sheet_path = os.path.join(output_dir, "_vision_jury_sheet.jpg")
    try:
        build_numbered_contact_sheet([c["local_path"] for c in shortlist], sheet_path)
    except Exception as exc:
        print(f"⚠️ Could not build vision contact sheet ({exc}); using technical score.")
        return {}

    meta_lines = "\n".join(
        f"- #{i + 1} ({c['source']}, tech={c.get('tech_score', 0):.0f}): {str(c.get('description', ''))[:100]}"
        for i, c in enumerate(shortlist)
    )
    prompt = f"""You are the Head Photo Editor for @blurry_plant_love, an ultra-aesthetic viral botanical Instagram page (think Kinfolk / Architectural Digest plant photography).

Look at this numbered contact sheet of {len(shortlist)} vertical plant photos labeled #1 to #{len(shortlist)}.
Target plant: "{plant_name}".
Metadata hints:
{meta_lines}

Score EVERY photo (#1..#{len(shortlist)}) strictly from 1 to 10:
- visual_wow (1-10): Scroll-stopping beauty! Gorgeous natural/golden-hour window light, lush healthy glossy/velvety foliage or vibrant blooms, creamy depth-of-field bokeh, cohesive clean aesthetic background. Be STRICT — ordinary flat snapshots are 4-6; only magazine-worthy stunners deserve 8-10!
- subject_purity (1-10): The plant IS the unmistakable hero. Penalize heavily if messy room clutter, people/faces/hands dominating frame, ugly plastic nursery tags, dead/brown/yellowing leaves, or sterile white cutout backgrounds appear.
- species_match (1-10): How accurately does the visible plant match "{plant_name}"?
- composition_4x5 (1-10): Well-framed vertical 4:5 Instagram composition (not awkwardly cropped or tilted).
- has_watermark_or_text (bool): true if ANY visible text, watermark, logo, or border frame appears.
- has_people_or_clutter (bool): true if a person, awkward hand, laptop, trash, or distracting clutter ruins the shot.
- detected_plant_name (string): The ACTUAL common plant name clearly visible in this photo (e.g. "Monstera Deliciosa", "White Moth Orchid", "Golden Pothos").
- visual_notes (string): 6-14 vivid words describing what makes THIS photo visually special (lighting, pot material, leaf texture, blooms, dew drops, shadows).

Return ONLY valid JSON:
{{
  "scores": [
    {{
      "index": 1,
      "visual_wow": 8,
      "subject_purity": 9,
      "species_match": 9,
      "composition_4x5": 8,
      "has_watermark_or_text": false,
      "has_people_or_clutter": false,
      "detected_plant_name": "{plant_name}",
      "visual_notes": "Sunbeams across glossy fenestrated leaves in a warm terracotta pot"
    }}
  ],
  "best_index": 1,
  "reason": "Brief 1-sentence reason why this shot will get the most saves and likes."
}}"""

    vision_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL_CHAIN[0], temperature=0.2)
    try:
        resp = vision_llm.invoke(
            [
                SystemMessage(content="You are an elite botanical photography editor. Output strict JSON only."),
                HumanMessage(content=prompt),
            ],
            image_paths=[sheet_path],
            response_mime_type="application/json",
            max_image_side=1152,
        )
        parsed = json.loads(_strip_json_fences(resp.content))
    except Exception as exc:
        print(f"⚠️ Vision jury unavailable ({_redact_secrets(str(exc))[:160]}); using technical score.")
        return {}

    scored_rows = []
    for row in parsed.get("scores", []) or []:
        try:
            idx1 = int(row.get("index", 0))
        except (TypeError, ValueError):
            continue
        if not (1 <= idx1 <= len(shortlist)):
            continue
        wow = float(row.get("visual_wow", 0) or 0)
        purity = float(row.get("subject_purity", 0) or 0)
        match = float(row.get("species_match", 0) or 0)
        comp = float(row.get("composition_4x5", 0) or 0)
        bad_wm = bool(row.get("has_watermark_or_text", False))
        bad_clutter = bool(row.get("has_people_or_clutter", False))
        composite = 0.44 * wow + 0.25 * purity + 0.18 * match + 0.13 * comp
        if bad_wm:
            composite -= 6.0
        if bad_clutter:
            composite -= 3.5
        scored_rows.append({
            "winner_idx": idx1 - 1,
            "composite_score": round(composite, 2),
            "visual_wow": round(wow, 1),
            "subject_purity": round(purity, 1),
            "species_match": round(match, 1),
            "composition_4x5": round(comp, 1),
            "has_watermark_or_text": bad_wm,
            "has_people_or_clutter": bad_clutter,
            "detected_plant_name": str(row.get("detected_plant_name") or "").strip(),
            "visual_notes": str(row.get("visual_notes") or "").strip(),
            "model_used": resp.model_used,
            "reason": str(parsed.get("reason") or "").strip(),
        })

    if not scored_rows:
        return {}
    scored_rows.sort(key=lambda r: (not r["has_watermark_or_text"], r["composite_score"], r["visual_wow"]), reverse=True)
    for r in scored_rows:
        flags = ""
        if r["has_watermark_or_text"]:
            flags += " [WATERMARK/TEXT]"
        if r["has_people_or_clutter"]:
            flags += " [CLUTTER]"
        print(
            f"   🎨 Jury #{r['winner_idx'] + 1} ({shortlist[r['winner_idx']]['source']}): "
            f"total={r['composite_score']:.2f} (wow={r['visual_wow']}, purity={r['subject_purity']}, "
            f"match={r['species_match']}, comp={r['composition_4x5']}){flags} — {r['detected_plant_name']}"
        )
    return scored_rows[0]


def _evaluate_plant_pool(plant_name: str, output_dir: str = "output") -> dict:
    """Gather, OpenCV-screen, and Gemini-Vision-rank candidates for a single plant name."""
    queries = [
        f"{plant_name} aesthetic houseplant sunlight",
        f"{plant_name} potted indoor plant",
        f"{plant_name} botanical close up leaves",
    ]
    all_candidates = []
    seen_ids = set()

    for q_idx, q in enumerate(queries):
        batch = []
        batch.extend(fetch_unsplash_candidates(q, per_page=18))
        batch.extend(fetch_pexels_candidates(q, per_page=18))
        batch.extend(fetch_pixabay_candidates(q, per_page=18))
        if q_idx == 0 and len(batch) < 6:
            batch.extend(fetch_inaturalist_candidates(plant_name, per_page=10))

        skipped_history = 0
        for c in batch:
            keys = candidate_history_keys(c)
            if not keys:
                continue
            if any(k in seen_ids for k in keys) or any(is_duplicate_image(k) for k in keys):
                skipped_history += 1
                continue
            for k in keys:
                seen_ids.add(k)
            c["history_id"] = keys[0]
            c["history_keys"] = keys
            c["score"] = score_image_candidate(c, plant_name=plant_name)
            all_candidates.append(c)
        if skipped_history:
            print(f"   ⏭️ Skipped {skipped_history} already-posted photo(s) from history.txt for query '{q}'.")

        if len(all_candidates) >= 18:
            break

    # Final safety fallback if a rare species yielded almost zero hits across all 4 APIs
    if len(all_candidates) < 3:
        for fallback_q in ("lush sunlit houseplant ceramic pot portrait", "aesthetic tropical indoor plant window light"):
            for c in (
                fetch_unsplash_candidates(fallback_q, per_page=15)
                + fetch_pexels_candidates(fallback_q, per_page=15)
            ):
                keys = candidate_history_keys(c)
                if not keys or any(k in seen_ids for k in keys) or any(is_duplicate_image(k) for k in keys):
                    continue
                for k in keys:
                    seen_ids.add(k)
                c["history_id"] = keys[0]
                c["history_keys"] = keys
                c["score"] = score_image_candidate(c, plant_name=plant_name)
                all_candidates.append(c)

    if not all_candidates:
        return {}

    shortlist = _build_diverse_shortlist(all_candidates, limit=9)
    print(
        f"🔍 Gathered {len(all_candidates)} unique candidates for '{plant_name}' "
        f"(shortlisted {len(shortlist)} across sources: "
        f"{sorted({c['source'] for c in shortlist})})"
    )

    passed_cands = []
    downloaded_fallback = []
    seen_dhashes = []
    for idx, cand in enumerate(shortlist, start=1):
        local_path = save_image_locally(cand["url"], plant_name, output_dir=output_dir, suffix=f"c{idx:02d}")
        if not local_path:
            continue
        cand = dict(cand)
        cand["local_path"] = local_path
        img_dhash = compute_image_dhash(local_path)
        if img_dhash:
            cand["dhash"] = img_dhash
            if is_duplicate_visual_hash(local_path, precomputed_hash=img_dhash):
                print(f"   ✗ cand #{idx:02d} ({cand['source']}) rejected: visual_duplicate_in_history(dhash={img_dhash})")
                continue
            if any(_hamming_distance_hex(img_dhash, prev_h) <= 6 for prev_h in seen_dhashes):
                print(f"   ✗ cand #{idx:02d} ({cand['source']}) rejected: visual_duplicate_in_batch(dhash={img_dhash})")
                continue
            seen_dhashes.append(img_dhash)
        ok, tech_score, metrics = score_image_technical_quality(local_path)
        cand["tech_score"] = tech_score
        cand["tech_metrics"] = metrics
        downloaded_fallback.append(cand)
        if ok:
            cand["combined_score"] = round(0.45 * cand["score"] + 0.55 * tech_score, 2)
            passed_cands.append(cand)
            print(f"   ✓ cand #{idx:02d} ({cand['source']}) tech={tech_score:.1f} {metrics}")
        else:
            print(f"   ✗ cand #{idx:02d} ({cand['source']}) rejected: {metrics.get('reason')}")
        if len(passed_cands) >= 6:
            break

    if not passed_cands:
        if not downloaded_fallback:
            return {}
        best = max(downloaded_fallback, key=lambda c: c.get("score", 0.0))
        return {
            "candidate": best,
            "plant_name": plant_name,
            "visual_notes": "",
            "vision_score": 0.0,
            "visual_wow": 0.0,
            "model_used": "",
        }

    passed_cands.sort(key=lambda c: c.get("combined_score", 0.0), reverse=True)
    jury = pick_best_image_with_vision(passed_cands, plant_name, output_dir=output_dir)
    if jury and jury.get("winner_idx") is not None:
        winner = passed_cands[jury["winner_idx"]]
        final_plant = plant_name
        det_name = jury.get("detected_plant_name", "").strip()
        if det_name and len(det_name) <= 45 and jury.get("species_match", 10.0) <= 5.5:
            print(f"🌿 Updating caption plant name to match actual winning photo: '{plant_name}' -> '{det_name}'")
            final_plant = det_name
        print(
            f"🏆 Vision Jury ({jury.get('model_used', 'gemini')}) picked #{jury['winner_idx'] + 1} "
            f"({winner['source']}, score={jury['composite_score']:.2f}/10, wow={jury['visual_wow']}/10): "
            f"{jury.get('reason', '')}"
        )
        return {
            "candidate": winner,
            "plant_name": final_plant,
            "visual_notes": jury.get("visual_notes", ""),
            "vision_score": float(jury.get("composite_score", 0.0)),
            "visual_wow": float(jury.get("visual_wow", 0.0)),
            "model_used": jury.get("model_used", ""),
        }

    best = passed_cands[0]
    return {
        "candidate": best,
        "plant_name": plant_name,
        "visual_notes": "",
        "vision_score": 0.0,
        "visual_wow": 0.0,
        "model_used": "",
    }


def _select_plant_candidate_result(plant_name: str, output_dir: str = "output", max_species_attempts: int = 2) -> dict:
    """Run multi-stage editorial selection across up to max_species_attempts without writing history.txt yet."""
    recent_lower = {p.lower() for p in _load_recent_plants(window=20)}
    tried = [plant_name]
    best_result = None

    for attempt in range(max_species_attempts):
        cur_plant = tried[-1]
        res = _evaluate_plant_pool(cur_plant, output_dir=output_dir)
        if res:
            if best_result is None or (
                res["vision_score"],
                res["visual_wow"],
                res["candidate"].get("combined_score", 0.0),
            ) > (
                best_result["vision_score"],
                best_result["visual_wow"],
                best_result["candidate"].get("combined_score", 0.0),
            ):
                best_result = res

            # Accept immediately if Vision Jury gave it a stunner score (or Vision was disabled/unavailable)
            if res["vision_score"] == 0.0 or (res["visual_wow"] >= 7.0 and res["vision_score"] >= 6.8):
                break
            if attempt + 1 < max_species_attempts:
                print(
                    f"🔁 Top shot for '{cur_plant}' was only wow={res['visual_wow']}/10 "
                    f"(below 7.0 magazine bar); trying a backup plant for an even better photo..."
                )
        tried_lower = {p.lower() for p in tried}
        pool_left = [p for p in PLANT_LIST if p.lower() not in tried_lower and p.lower() not in recent_lower]
        if not pool_left:
            pool_left = [p for p in PLANT_LIST if p.lower() not in tried_lower]
        if not pool_left:
            break
        tried.append(random.choice(pool_left))

    if not best_result:
        raise RuntimeError(f"No unique HD plant image found for '{plant_name}'.")
    return best_result


def choose_next_plant(history_file: str = "history.txt", cooldown: int = 20) -> str:
    """Pick a random plant from PLANT_LIST while avoiding recently posted plants."""
    recent = {p.lower() for p in _load_recent_plants(history_file=history_file, window=cooldown)}
    fresh_pool = [p for p in PLANT_LIST if p.lower() not in recent]
    return random.choice(fresh_pool or PLANT_LIST)


def select_amazing_plant_photo(plant_name: str, output_dir: str = "output", max_species_attempts: int = 2) -> tuple:
    """
    Multi-stage editorial selector: searches Unsplash/Pexels/Pixabay/iNaturalist, runs bokeh-aware
    OpenCV quality scoring, and has Gemini Vision pick the single most breathtaking 4:5 plant photo.
    If the first plant's top shot falls below the aesthetic bar (wow < 7.0), tries a backup plant
    and returns the absolute best winner: (url, local_path, source, verified_plant_name, visual_notes).
    """
    best_result = _select_plant_candidate_result(
        plant_name,
        output_dir=output_dir,
        max_species_attempts=max_species_attempts,
    )
    winner = best_result["candidate"]
    save_image_to_history(winner["history_id"])
    print(
        f"✅ Final selected photo ({winner['source']}, plant='{best_result['plant_name']}', "
        f"tech={winner.get('tech_score', 0):.1f}, vision={best_result['vision_score']:.2f}/10): {winner['url']}"
    )
    return (
        winner["url"],
        winner["local_path"],
        winner["source"],
        best_result["plant_name"],
        best_result["visual_notes"],
    )


def select_best_plant_image(plant_name: str, output_dir: str = "output") -> tuple:
    """Backwards-compatible wrapper returning (selected_url, local_path, source_name)."""
    url, local_path, source, _, _ = select_amazing_plant_photo(plant_name, output_dir=output_dir)
    return url, local_path, source


def search_plant_image(query: str) -> str:
    """Backwards-compatible helper returning the best image URL."""
    url, _, _ = select_best_plant_image(query)
    return url


def _resolve_history_path(history_file: str = "history.txt") -> str:
    return history_file if os.path.isabs(history_file) else os.path.join(BASE_DIR, history_file)


def _load_history_entries(history_file: str = "history.txt") -> set:
    history_path = _resolve_history_path(history_file)
    if not os.path.exists(history_path):
        return set()
    with open(history_path, "r", encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


def _load_history_dhashes(history_file: str = "history.txt") -> list:
    history_path = _resolve_history_path(history_file)
    if not os.path.exists(history_path):
        return []
    hashes = []
    with open(history_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip().lower()
            if s.startswith("dhash:") and len(s) == 22:
                hashes.append(s[6:])
    return hashes


def _load_recent_plants(history_file: str = "history.txt", window: int = 20) -> list:
    history_path = _resolve_history_path(history_file)
    if not os.path.exists(history_path):
        return []
    plants = []
    with open(history_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.lower().startswith("plant:"):
                name = s[6:].strip()
                if name:
                    plants.append(name)
    return plants[-window:] if window > 0 else plants


def compute_image_dhash(image_path: str) -> str:
    """Compute a 64-bit perceptual difference hash (16 lowercase hex chars) to catch cross-site re-uploads."""
    if not image_path or not os.path.exists(image_path):
        return ""
    try:
        img = Image.open(image_path).convert("L").resize((9, 8), Image.LANCZOS)
        pixels = list(img.getdata())
        if len(pixels) != 72:
            return ""
        bits = 0
        for row in range(8):
            offset = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
        return f"{bits:016x}"
    except Exception:
        return ""


def _hamming_distance_hex(h1: str, h2: str) -> int:
    if len(h1) != 16 or len(h2) != 16:
        return 64
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")
    except ValueError:
        return 64


def is_duplicate_visual_hash(
    image_path: str,
    history_file: str = "history.txt",
    max_hamming: int = 6,
    precomputed_hash: str = "",
) -> bool:
    """Return True if an image matches any previously posted perceptual dHash within max_hamming bits."""
    cur_hash = (precomputed_hash or compute_image_dhash(image_path)).strip().lower()
    if len(cur_hash) != 16:
        return False
    for prev_hash in _load_history_dhashes(history_file=history_file):
        if _hamming_distance_hex(cur_hash, prev_hash) <= max_hamming:
            return True
    return False


def candidate_history_keys(cand: dict) -> list:
    """Return all canonical deduplication IDs for a candidate (both API ID and URL-extracted photo ID)."""
    keys = []
    raw_hid = str(cand.get("history_id") or "").strip()
    if raw_hid:
        keys.append(raw_hid)
    url = str(cand.get("url") or "").strip()
    if url:
        url_id = extract_image_id(url).strip()
        if url_id and url_id.lower() not in {k.lower() for k in keys}:
            keys.append(url_id)
    return keys


def is_candidate_in_history(cand: dict, local_image_path: str = "", history_file: str = "history.txt") -> bool:
    """Final pre-publish guard checking every canonical ID and perceptual visual hash against history.txt."""
    for key in candidate_history_keys(cand):
        if is_duplicate_image(key, history_file=history_file):
            return True
    if local_image_path and is_duplicate_visual_hash(local_image_path, history_file=history_file, precomputed_hash=cand.get("dhash", "")):
        return True
    return False


def record_published_history(
    keys: list,
    *,
    image_path: str = "",
    plant_name: str = "",
    dhash: str = "",
    history_file: str = "history.txt",
) -> list:
    """Append all new canonical IDs, perceptual dHash, and plant cooldown marker after a successful publish."""
    history_path = _resolve_history_path(history_file)
    existing = _load_history_entries(history_file=history_file)
    to_write = []
    for k in (keys or []):
        clean = str(k or "").strip()
        if clean and clean.lower() not in existing:
            to_write.append(clean)
            existing.add(clean.lower())
    img_hash = (dhash or compute_image_dhash(image_path)).strip().lower()
    if len(img_hash) == 16:
        dhash_entry = f"dhash:{img_hash}"
        if dhash_entry not in existing:
            to_write.append(dhash_entry)
            existing.add(dhash_entry)
    clean_plant = re.sub(r"\s+", " ", str(plant_name or "").strip()).lower()
    if clean_plant:
        to_write.append(f"plant:{clean_plant}")
    if to_write:
        needs_newline = False
        if os.path.exists(history_path) and os.path.getsize(history_path) > 0:
            with open(history_path, "rb") as rf:
                rf.seek(-1, os.SEEK_END)
                needs_newline = rf.read(1) != b"\n"
        with open(history_path, "a", encoding="utf-8") as f:
            if needs_newline:
                f.write("\n")
            for entry in to_write:
                f.write(entry + "\n")
    return to_write


def is_duplicate_image(url_or_id: str, history_file: str = "history.txt") -> bool:
    image_id = (extract_image_id(url_or_id) if "://" in url_or_id else url_or_id).strip().lower()
    if not image_id:
        return False
    return image_id in _load_history_entries(history_file=history_file)


def save_image_to_history(url_or_id: str, history_file: str = "history.txt"):
    image_id = (extract_image_id(url_or_id) if "://" in url_or_id else url_or_id).strip()
    if not image_id:
        return
    if is_duplicate_image(image_id, history_file=history_file):
        return
    history_path = _resolve_history_path(history_file)
    with open(history_path, "a", encoding="utf-8") as f:
        f.write(image_id + "\n")


# Helper: limit to 30 hashtags max
def limit_hashtags(caption: str) -> str:
    """
    Truncates hashtags in the caption to the first 30 occurrences,
    but preserves all other whitespace and formatting.
    """
    # Find all hashtags
    tags = re.findall(r"#\w+", caption)
    if len(tags) <= 30:
        return caption

    # Determine which tags to keep
    keep = set(tags[:30])

    # Walk through the caption, building output piece by piece
    out = []
    for part in re.split(r"(#\w+)", caption):
        # If it's a hashtag, decide to keep or drop.
        if part.startswith("#"):
            if part in keep:
                out.append(part)
                # Once we've appended it, remove from 'keep' so duplicates beyond first aren't counted
                keep.remove(part)
            # else: drop it (append nothing)
        else:
            # Non-hashtag text: preserve exactly as-is
            out.append(part)

    # Join everything and then collapse any runs of more than one space into a single space only *between* words,
    # but keep leading/trailing spaces intact.
    result = "".join(out)

    # Now tidy up only excessive *inter-word* spaces:
    # Replace three or more spaces with exactly two (as a visual “buffer”),
    # and two spaces with one, but leave single spaces alone.
    # You can tweak these rules if you want to preserve double-spaces after sentences, etc.
    def collapse(match):
        s = match.group(0)
        if len(s) >= 3:
            return "  "
        else:
            return " "

    return re.sub(r" {2,}", collapse, result)


# List of plants, hook list, and helper functions (search_plant_image, generate_caption, build_query) go here
# ... [Keep your existing search_plant_image and generate_caption implementations]

def _persist_env_var(key: str, value: str) -> None:
    """Updates a key=value entry in the local .env file if it exists (never writes .env in CI)."""
    if os.getenv("GITHUB_ACTIONS", "").lower() == "true":
        return
    env_file = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(env_file):
        return
    with open(env_file, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    updated = False
    for i, line in enumerate(lines):
        if line.startswith(f"{key}="):
            lines[i] = f"{key}={value}"
            updated = True
            break
    if not updated:
        lines.append(f"{key}={value}")
    with open(env_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    try:
        os.chmod(env_file, 0o600)
    except OSError:
        pass


def _exchange_for_permanent_page_token(source_token: str, fb_app_id: str, fb_app_secret: str) -> str:
    """Exchange a valid Facebook User token for a 60-day token and derive a non-expiring Page token via /me/accounts."""
    ex_resp = requests.get(
        f"{BASE_URL}/oauth/access_token",
        params={
            "grant_type": "fb_exchange_token",
            "client_id": fb_app_id,
            "client_secret": fb_app_secret,
            "fb_exchange_token": source_token,
        },
        timeout=HTTP_TIMEOUT,
    ).json()
    long_user_token = ex_resp.get("access_token")
    if not long_user_token:
        return ""

    _persist_env_var("IG_USER_TOKEN", long_user_token)
    os.environ["IG_USER_TOKEN"] = long_user_token
    final_token = long_user_token

    pages_resp = requests.get(
        f"{BASE_URL}/me/accounts",
        headers={"Authorization": f"Bearer {long_user_token}"},
        params={"fields": "id,name,access_token,instagram_business_account"},
        timeout=HTTP_TIMEOUT,
    ).json()
    for page in pages_resp.get("data", []):
        ig_acct = (page.get("instagram_business_account") or {}).get("id")
        if ig_acct == IG_USER_ID and page.get("access_token"):
            final_token = page["access_token"]
            print("✅ Obtained permanent non-expiring Page/Instagram access token via /me/accounts!")
            break
    return final_token


def ensure_long_lived_ig_token(fail_on_invalid: bool = False) -> str:
    """
    Checks IG_ACCESS_TOKEN validity & expiration before wasting image/Gemini/Cloudinary calls.
    - Supports Meta Business System User tokens (never expire, survive password changes).
    - Supports Facebook Page/User tokens via /debug_token (auto-exchanges if < 45 days remain
      or recovers via a distinct IG_USER_TOKEN if IG_ACCESS_TOKEN is invalid).
    - Supports Instagram-Login tokens (IG...) via graph.instagram.com /me.
    """
    global ACCESS_TOKEN
    token = (ACCESS_TOKEN or "").strip()
    if not token:
        msg = "❌ IG_ACCESS_TOKEN secret is missing or empty."
        if fail_on_invalid:
            raise RuntimeError(msg)
        print(msg)
        return ""

    # Path A: Instagram-Login token (IG...) verified on graph.instagram.com
    if token.startswith("IG"):
        try:
            me_resp = requests.get(
                f"{IG_GRAPH_URL}/me",
                headers={"Authorization": f"Bearer {token}"},
                params={"fields": "id,username"},
                timeout=HTTP_TIMEOUT,
            ).json()
            if me_resp.get("error"):
                err = _redact_secrets(str(me_resp["error"]), (token,))
                msg = (
                    f"❌ Instagram-Login token is invalid/expired: {err}. "
                    "Re-generate IG_ACCESS_TOKEN (or switch to a never-expiring Meta Business System User token)."
                )
                if fail_on_invalid:
                    raise RuntimeError(msg)
                print(msg)
                return token
            print(f"🔒 Instagram-Login token verified cleanly (@{me_resp.get('username', 'unknown')}).")
            return token
        except RuntimeError:
            raise
        except Exception as e:
            warn = _redact_secrets(str(e), (token,))
            if fail_on_invalid:
                raise RuntimeError(f"❌ Instagram token check failed: {warn}") from e
            print(f"⚠️ Instagram token check/refresh warning: {warn}")
            return token

    # Path B: Facebook Graph / Meta Business System User / Page token (EAA...)
    fb_app_id = os.getenv("FB_APP_ID", "").strip()
    fb_app_secret = os.getenv("FB_APP_SECRET", "").strip()
    app_token = f"{fb_app_id}|{fb_app_secret}" if (fb_app_id and fb_app_secret) else token

    try:
        dbg_resp = requests.get(
            f"{BASE_URL}/debug_token",
            headers={"Authorization": f"Bearer {app_token}"},
            params={"input_token": token},
            timeout=HTTP_TIMEOUT,
        ).json()
        data = dbg_resp.get("data", {})
        is_valid = data.get("is_valid", False)
        expires_at = data.get("expires_at")

        if not is_valid:
            err_obj = data.get("error", dbg_resp)
            fallback_user_tok = (os.getenv("IG_USER_TOKEN") or "").strip()
            if fallback_user_tok and fallback_user_tok != token and fb_app_id and fb_app_secret:
                print("🔄 IG_ACCESS_TOKEN invalid; attempting recovery via IG_USER_TOKEN...")
                recovered = _exchange_for_permanent_page_token(fallback_user_tok, fb_app_id, fb_app_secret)
                if recovered:
                    ACCESS_TOKEN = recovered
                    os.environ["IG_ACCESS_TOKEN"] = recovered
                    _persist_env_var("IG_ACCESS_TOKEN", recovered)
                    print("✅ Recovered valid Instagram token from IG_USER_TOKEN.")
                    return ACCESS_TOKEN

            err_safe = _redact_secrets(str(err_obj), (token, app_token))
            subcode = err_obj.get("subcode") if isinstance(err_obj, dict) else None
            hint = (
                " Meta revoked this login session (subcode=460: password change, security check, or exposed token). "
                "Generate a never-expiring Meta Business System User token and update the IG_ACCESS_TOKEN GitHub Secret."
                if subcode == 460
                else " Update the IG_ACCESS_TOKEN GitHub Secret with a valid never-expiring Meta Business System User token."
            )
            msg = f"⚠️ Instagram token is invalid/expired: {err_safe}.{hint}"
            if fail_on_invalid:
                raise RuntimeError(msg)
            print(msg)
            return token

        if expires_at == 0:
            tok_type = str(data.get("type") or "PAGE").upper()
            print(f"🔒 Instagram token is a permanent non-expiring {tok_type} token.")
            return token

        remaining_days = (expires_at - time.time()) / 86400 if expires_at else 0
        print(f"🔑 Instagram token expires in {remaining_days:.1f} days.")

        if remaining_days < 45 and fb_app_id and fb_app_secret:
            print("🔄 Exchanging/refreshing Instagram token for a permanent Page token...")
            source_token = (os.getenv("IG_USER_TOKEN") or "").strip() or token
            final_token = _exchange_for_permanent_page_token(source_token, fb_app_id, fb_app_secret)
            if final_token:
                ACCESS_TOKEN = final_token
                os.environ["IG_ACCESS_TOKEN"] = final_token
                _persist_env_var("IG_ACCESS_TOKEN", final_token)
                print("✅ Refreshed IG_ACCESS_TOKEN saved to .env.")
    except RuntimeError:
        raise
    except Exception as e:
        warn = _redact_secrets(str(e), (token, app_token))
        if fail_on_invalid:
            raise RuntimeError(f"❌ Instagram token check failed: {warn}") from e
        print(f"⚠️ Instagram token check/refresh warning: {warn}")

    return ACCESS_TOKEN


def wait_for_media_container(container_id: str, max_wait_seconds: int = 120, poll_interval: int = 3) -> None:
    """
    Polls the Instagram Graph API container status until it is FINISHED processing.
    Prevents Graph API error 9007 ('Media ID is not available') on publish.
    """
    api_base = _meta_base_url_for_token(ACCESS_TOKEN)
    endpoint = f"{api_base}/{container_id}"
    headers = {"Authorization": f"Bearer {ACCESS_TOKEN}"}
    params = {"fields": "status_code,status"}
    elapsed = 0
    while elapsed < max_wait_seconds:
        resp = requests.get(endpoint, headers=headers, params=params, timeout=HTTP_TIMEOUT).json()
        status_code = resp.get("status_code")
        print(f"⏳ Instagram container {container_id} status: {status_code or _redact_secrets(str(resp))}")
        if status_code == "FINISHED":
            return
        if status_code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram media container processing failed: {_redact_secrets(str(resp))}")
        time.sleep(poll_interval)
        elapsed += poll_interval
    raise TimeoutError(f"Timed out waiting for Instagram container {container_id} to finish processing.")


def publish_photo(image_url: str, caption: str, *, skip_token_check: bool = False) -> dict:
    """
    Uploads an image to Instagram via Graph API v22.0 and publishes it.
    Returns the API response as a dict.
    """
    if not skip_token_check:
        ensure_long_lived_ig_token(fail_on_invalid=True)
    if not IG_USER_ID or not re.fullmatch(r"\d+", str(IG_USER_ID).strip()):
        raise ValueError("IG_USER_ID must be a numeric Instagram Business/Creator account ID.")
    caption = limit_hashtags(caption)
    print(f"Generated caption after limit: {caption}")

    api_base = _meta_base_url_for_token(ACCESS_TOKEN)
    auth_headers = {"Authorization": f"Bearer {ACCESS_TOKEN}"}

    # 1. Create a media container
    create_endpoint = f"{api_base}/{IG_USER_ID}/media"
    create_payload = {
        "image_url": image_url,
        "caption": caption,
    }
    resp = requests.post(create_endpoint, headers=auth_headers, data=create_payload, timeout=HTTP_TIMEOUT)
    if resp.status_code != 200:
        raise RuntimeError(f"❌ create-media error: {_redact_secrets(resp.text[:500])}")
    container_id = resp.json().get("id")
    print("✅ media container id:", container_id)

    # 2. Wait for container to finish processing before publishing
    wait_for_media_container(container_id)

    # 3. Publish the container
    publish_endpoint = f"{api_base}/{IG_USER_ID}/media_publish"
    publish_payload = {
        "creation_id": container_id,
    }
    pub_resp = requests.post(publish_endpoint, headers=auth_headers, data=publish_payload, timeout=HTTP_TIMEOUT)
    if pub_resp.status_code != 200:
        raise RuntimeError(f"❌ publish-media error: {_redact_secrets(pub_resp.text[:500])}")
    print("✅ publish success:", pub_resp.json())
    return pub_resp.json()


def generate_info_comment(
    plant: str,
    *,
    local_image_path: str = "",
    visual_notes: str = "",
) -> str:
    """
    Generates a genuinely helpful, scannable botanical quick-guide first comment
    (scientific name, native origin, light, watering, humidity/temp, soil, pet safety, fun fact).
    Plain text only — zero markdown symbols, zero URLs, zero hashtags.
    """
    visual_ctx = (
        f"\nVisible photo details: {visual_notes.strip()}\n"
        if visual_notes and visual_notes.strip()
        else ""
    )
    prompt = f"""
You are a friendly botanist writing the first informational comment under an Instagram photo of "{plant}" for @blurry_plant_love.{visual_ctx}
Write a crisp, accurate, save-worthy Botanical Quick Guide with this EXACT layout:

🌿 Botanical Quick Guide: {plant} (Scientific Name)

• Origin: Native region & natural habitat (1 short phrase)
• Light: Exact indoor light sweet spot
• Water: Clear, practical watering cue (not vague advice)
• Humidity & Temp: Ideal % range and °C / °F range
• Soil: Best potting mix
• Pet Safety: Clearly state "Pet-safe (non-toxic)" OR "Toxic to cats & dogs if ingested"

✨ Did you know? One genuinely fascinating, accurate botanical fact about {plant}.

Rules:
- Plain text ONLY (no markdown **, *, _, `, no HTML).
- NO URLs, NO links, NO hashtags, NO "comment below" spam.
- Keep the entire comment under 850 characters so it reads cleanly in Instagram comments.
- Double-check scientific name and pet toxicity carefully for accuracy.
    """.strip()

    info_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL_CHAIN[0], temperature=0.4)
    img_list = [local_image_path] if (local_image_path and os.path.exists(local_image_path)) else None
    response = info_llm.invoke(
        [
            SystemMessage(content="You are an expert botanist writing accurate, concise, plain-text Instagram plant guides."),
            HumanMessage(content=prompt),
        ],
        image_paths=img_list,
        max_image_side=768,
    )
    print(f"📝 Informational comment generated with {response.model_used or info_llm.model} (vision={'yes' if img_list else 'no'}).")
    cleaned = re.sub(r"https?://\S+|www\.\S+", "", response.content.strip())
    cleaned = re.sub(r"[*_`]", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:1800]


def post_first_comment(media_id: str, comment_text: str, *, initial_delay: float = 3.0) -> dict:
    """
    Posts an informational first comment on a freshly published Instagram post via Graph API.
    Retries once on transient errors; logs a clear non-fatal warning if comment scope is missing.
    """
    mid = str(media_id or "").strip()
    msg = str(comment_text or "").strip()
    if not mid or not msg:
        return {"skipped": True, "reason": "missing media_id or comment_text"}
    if initial_delay > 0:
        time.sleep(initial_delay)

    api_base = _meta_base_url_for_token(ACCESS_TOKEN)
    endpoint = f"{api_base}/{mid}/comments"
    headers = {"Authorization": f"Bearer {ACCESS_TOKEN}"}
    payload = {"message": msg}

    for attempt in range(2):
        try:
            resp = requests.post(endpoint, headers=headers, data=payload, timeout=HTTP_TIMEOUT)
            if resp.status_code == 200:
                data = resp.json()
                print(f"💬 Informational first comment posted! comment_id={data.get('id')}")
                return data
            try:
                err_body = resp.json().get("error", {})
            except Exception:
                err_body = {}
            err_code = err_body.get("code")
            err_msg = str(err_body.get("message") or resp.text[:300])
            if attempt == 0 and (resp.status_code >= 500 or err_code in (2, 24, 9007)):
                print(f"⏳ Comment endpoint returned transient error (HTTP {resp.status_code}, code={err_code}); retrying in 5s...")
                time.sleep(5)
                continue
            safe_err = _redact_secrets(err_msg)
            if err_code in (10, 190, 200) or "permission" in err_msg.lower() or "capability" in err_msg.lower():
                print(
                    f"⚠️ Skipped auto first comment due to missing Meta token permission "
                    f"(HTTP {resp.status_code}, code={err_code}: {safe_err}). "
                    "Add 'instagram_manage_comments' (or 'instagram_business_manage_comments') to your System User token to enable."
                )
                return {"skipped": True, "code": err_code, "reason": "missing_permission"}
            print(f"⚠️ Could not post informational first comment (HTTP {resp.status_code}, code={err_code}): {safe_err}")
            return {"skipped": True, "code": err_code, "reason": safe_err}
        except Exception as exc:
            if attempt == 0:
                time.sleep(5)
                continue
            safe_exc = _redact_secrets(str(exc))
            print(f"⚠️ Informational comment request failed: {safe_exc}")
            return {"skipped": True, "reason": safe_exc}
    return {"skipped": True, "reason": "exhausted_retries"}


def build_query(plant_name):
    return f"{plant_name} indoor pot"


def generate_caption(
    plant: str,
    image_url: str,
    *,
    local_image_path: str = "",
    visual_notes: str = "",
) -> str:
    """
    Generates an engagement-optimized, vision-grounded Instagram caption designed for saves,
    comments, and follower growth (Hook -> Save-Worthy Care Tip -> Comment Question -> Clean Hashtags).
    """
    visual_ctx = f"\nPhoto observation from our editor: {visual_notes.strip()}\n" if visual_notes and visual_notes.strip() else ""
    prompt = f"""
You are a top botanical Instagram growth strategist for @blurry_plant_love (a fast-growing houseplant community).

Write a high-engagement caption for the attached stunning photo of "{plant}"{visual_ctx} with this exact structure:
1. HOOK LINE: One short, intriguing, relatable or surprising sentence about {plant} that subtly connects to the visual mood/lighting/foliage visible in the photo (with 1-2 fitting emojis).
2. CARE SECRET (SAVE-WORTHY): A blank line, then "🌱 Care Secret:" followed by 2 crisp, practical sentences on how to make {plant} thrive (light, watering, humidity, or propagation tip people want to save).
3. COMMENT PROMPT: A blank line, then one easy-to-answer question asking readers about their experience with {plant} (e.g., "Do you have one in your collection, or is it still on your wishlist? 👇").

Rules:
- Plain text only (no markdown asterisks **, no HTML).
- Keep the body under 700 characters so it is punchy and easy to read.
- Do NOT include hashtags (I will append curated hashtags separately).
    """

    messages = [
        SystemMessage(content="You write viral, save-worthy Instagram captions for houseplant lovers."),
        HumanMessage(content=prompt)
    ]
    img_list = [local_image_path] if (local_image_path and os.path.exists(local_image_path)) else None
    response = llm.invoke(messages, image_paths=img_list, max_image_side=768)
    print(f"✍️ Caption generated with {response.model_used or llm.model} (vision={'yes' if img_list else 'no'}).")
    gemini_caption = re.sub(r"[*_`]", "", response.content.strip())

    plant_slug = re.sub(r"[^a-zA-Z0-9]", "", plant).lower() or "houseplant"
    plant_tag = f"#{plant_slug}"
    curated_tags = " ".join(dict.fromkeys([
        plant_tag,
        "#houseplants", "#plantcare", "#urbanjungle",
        "#indoorplants", "#plantlover", "#plantcommunity", "#botanical",
    ]))

    final_caption = (
        f"{gemini_caption}\n\n"
        f"🪴 Save this tip for later & follow @blurry_plant_love for daily plant care + green inspiration.\n\n"
        f"{curated_tags}"
    )
    return final_caption


def save_image_locally(image_image_url: str, plant_name: str, output_dir: str = "output", suffix: str = "") -> str:
    """
    Downloads the image from the provided URL and saves it locally
    in the specified output directory with a sanitized plant slug, timestamp, and optional suffix.
    Returns the local file path.
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_plant = re.sub(r"[^a-z0-9]+", "_", plant_name.lower()).strip("_")[:40] or "plant"
    safe_suffix = re.sub(r"[^a-zA-Z0-9_-]+", "", str(suffix or "")).strip("_")
    suffix_part = f"_{safe_suffix}" if safe_suffix else ""
    file_name = f"{safe_plant}_{timestamp}{suffix_part}.jpg"
    output_path = os.path.join(output_dir, file_name)

    try:
        headers = {"User-Agent": "PlantgramBot/1.0"}
        resp = requests.get(image_image_url, headers=headers, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        with open(output_path, "wb") as out_file:
            out_file.write(resp.content)
        print(f"Image saved locally at: {output_path}")
        return output_path
    except Exception as e:
        print(f"Failed to save image locally for {plant_name}: {e}")
        return ""


def _compute_saliency_center(rgb_image) -> tuple:
    """Estimate (cx_frac, cy_frac) of the main botanical subject via Sobel edges + HSV saturation."""
    h, w = rgb_image.shape[:2]
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_max = float(np.percentile(grad, 99)) or 1.0
    grad_norm = np.clip(grad / grad_max, 0.0, 1.0)

    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    sat_norm = hsv[:, :, 1].astype(np.float32) / 255.0
    sal = 0.65 * grad_norm + 0.35 * sat_norm

    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    center_bias = np.clip(1.0 - 0.35 * (xx * xx + yy * yy), 0.25, 1.0)
    weights = sal * center_bias
    total = float(np.sum(weights))
    if total <= 1e-6:
        return 0.5, 0.5

    cx = float(np.sum(weights * np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :])) / total
    cy = float(np.sum(weights * np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None])) / total
    # Damp toward geometric center so framing stays naturally balanced
    return 0.65 * cx + 0.35 * 0.5, 0.65 * cy + 0.35 * 0.5


def enhance_plant_image(input_path: str, output_path: str) -> None:
    """
    Frames the photo to Instagram's optimal 4:5 portrait (1080x1350) using saliency-guided
    cropping so the plant stays centered, then applies subtle editorial botanical grading
    (blended LAB CLAHE micro-contrast, gentle foliage vibrancy, and clean unsharp masking).
    """
    image = cv2.imread(input_path)
    if image is None:
        raise RuntimeError(f"Could not read image at {input_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Smart saliency-guided 4:5 crop center before resizing
    cx_frac, cy_frac = _compute_saliency_center(rgb)

    # Subtle micro-contrast via LAB L-channel CLAHE blended at 25% (preserves soft shadows & highlights)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    l_enhanced = cv2.addWeighted(clahe.apply(l_ch), 0.25, l_ch, 0.75, 0)
    rgb = cv2.cvtColor(cv2.merge([l_enhanced, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    # Gentle natural green vibrancy (skip near-neutral pixels so white/beige walls stay clean)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    mask_green = (h > 35) & (h < 90) & (s > 25)
    s[mask_green] = np.clip(s[mask_green].astype(np.float32) * 1.10, 0, 255).astype(np.uint8)
    enhanced_rgb = cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2RGB)

    img = Image.fromarray(enhanced_rgb)

    # Saliency-guided crop to 4:5 portrait (0.8 aspect ratio) and resize to 1080x1350
    w, h_px = img.size
    target_ratio = 4 / 5
    current_ratio = w / max(h_px, 1)
    if current_ratio > target_ratio:
        new_w = int(h_px * target_ratio)
        left = int(round(cx_frac * w - new_w / 2.0))
        left = max(0, min(left, w - new_w))
        img = img.crop((left, 0, left + new_w, h_px))
    elif current_ratio < target_ratio:
        new_h = int(w / target_ratio)
        top = int(round(cy_frac * h_px - new_h / 2.0))
        top = max(0, min(top, h_px - new_h))
        img = img.crop((0, top, w, top + new_h))

    img = img.resize((1080, 1350), Image.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(1.06)
    img = ImageEnhance.Color(img).enhance(1.04)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=115, threshold=3))

    img.save(output_path, format="JPEG", quality=95, subsampling=0, optimize=True, progressive=True)
    print(f"Enhanced 4:5 editorial image saved to {output_path} (crop_center=({cx_frac:.2f},{cy_frac:.2f}))")


def upload_to_cloudinary(local_path: str) -> str:
    result = cloudinary.uploader.upload(local_path)
    return result["secure_url"]


def extract_image_id(url: str) -> str:
    """
    Extracts a unique image ID from Unsplash, Pexels, Pixabay, or iNaturalist URLs.
    """
    if "unsplash.com" in url:
        match = re.search(r"(photo-\w+)", url)
    elif "pexels.com" in url:
        match = re.search(r"(pexels-photo-\d+)", url)
    elif "pixabay.com" in url:
        match = re.search(r"(\d+)_\d+", url)
        if match:
            return f"pixabay-{match.group(1)}"
    elif "inaturalist" in url:
        match = re.search(r"/photos/(\d+)/", url)
        if match:
            return f"inat-{match.group(1)}"
    else:
        match = None

    return match.group(1) if match else url.split("/")[-1].split("?")[0]


# Main execution
if __name__ == "__main__":
    ensure_long_lived_ig_token(fail_on_invalid=True)
    if "--check-token" in sys.argv[1:]:
        print("✅ Instagram token health check passed.")
        sys.exit(0)

    hist_entries = _load_history_entries()
    hist_hashes = _load_history_dhashes()
    recent_plants = _load_recent_plants(window=20)
    id_count = sum(1 for e in hist_entries if not e.startswith(("dhash:", "plant:")))
    print(
        f"📚 Loaded history.txt: {id_count} unique posted photo IDs, "
        f"{len(hist_hashes)} visual dHashes, {len(recent_plants)} recent plant(s) in cooldown."
    )

    plant_name = choose_next_plant(cooldown=20)
    print(f"Selected plant: {plant_name}")

    best_result = _select_plant_candidate_result(plant_name)
    winner = best_result["candidate"]
    image_url = winner["url"]
    local_image_path = winner["local_path"]
    source_name = winner["source"]
    verified_plant = best_result["plant_name"]
    visual_notes = best_result["visual_notes"]
    winner_keys = candidate_history_keys(winner)

    if is_candidate_in_history(winner, local_image_path):
        raise RuntimeError(f"❌ Aborted duplicate post: candidate {winner_keys} already exists in history.txt.")

    print(
        f"✅ Final selected photo ({source_name}, plant='{verified_plant}', "
        f"tech={winner.get('tech_score', 0):.1f}, vision={best_result['vision_score']:.2f}/10, "
        f"keys={winner_keys}): {image_url}"
    )

    caption = generate_caption(
        verified_plant,
        image_url,
        local_image_path=local_image_path,
        visual_notes=visual_notes,
    )
    print(f"Generated caption:\n{caption}")

    enhanced_path = f"{os.path.splitext(local_image_path)[0]}_enhanced.jpg"
    enhance_plant_image(local_image_path, enhanced_path)

    cloudinary_url = upload_to_cloudinary(enhanced_path)

    result = publish_photo(cloudinary_url, caption, skip_token_check=True)
    print(f"Post published: {result}")

    # Record ALL canonical IDs + perceptual dHash + plant cooldown immediately after publish succeeds
    recorded = record_published_history(
        winner_keys,
        image_path=local_image_path,
        plant_name=verified_plant,
        dhash=winner.get("dhash", ""),
    )
    print(f"🗂️ Saved to history.txt: {recorded}")

    # Post informational botanical quick-guide as the first comment (non-fatal if comment scope missing)
    media_id = str(result.get("id") or "").strip()
    if media_id:
        try:
            info_comment = generate_info_comment(
                verified_plant,
                local_image_path=local_image_path,
                visual_notes=visual_notes,
            )
            print(f"Generated informational comment:\n{info_comment}")
            comment_res = post_first_comment(media_id, info_comment)
            print(f"First comment result: {comment_res}")
        except Exception as comment_exc:
            print(f"⚠️ Non-fatal error while creating informational comment: {_redact_secrets(str(comment_exc))}")

