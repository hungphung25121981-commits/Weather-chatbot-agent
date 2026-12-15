import asyncio
import re
import unicodedata
from weakref import WeakKeyDictionary

import httpx
from cachetools import TTLCache
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from weather_chatbot.config import get_settings


settings = get_settings()
geo_cache: TTLCache = TTLCache(maxsize=256, ttl=86400)
weather_cache: TTLCache = TTLCache(
    maxsize=settings.weather_cache_maxsize,
    ttl=settings.weather_cache_ttl_sec,
)
_http_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


def _get_http_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _http_clients.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(timeout=settings.weather_timeout_sec)
        _http_clients[loop] = client
    return client


# Theo quy uoc chuan quoc te (Open-Meteo WMO Weather interpretation codes)
WMO_CODES: dict[int, str] = {
    0: "Trời quang",
    1: "Ít mây",
    2: "Có mây rải rác",
    3: "Nhiều mây",
    45: "Có sương mù",
    48: "Sương mù đóng băng",
    51: "Mưa phùn nhẹ",
    53: "Mưa phùn vừa",
    55: "Mưa phùn dày",
    56: "Mưa phùn đóng băng nhẹ",
    57: "Mưa phùn đóng băng dày",
    61: "Mưa nhỏ",
    63: "Mưa vừa",
    65: "Mưa to",
    66: "Mưa đóng băng nhẹ",
    67: "Mưa đóng băng nặng",
    71: "Tuyết rơi nhẹ",
    73: "Tuyết rơi vừa",
    75: "Tuyết rơi dày",
    77: "Mưa tuyết dạng hạt",
    80: "Mưa rào nhẹ",
    81: "Mưa rào vừa",
    82: "Mưa rào rất to",
    85: "Mưa tuyết nhẹ",
    86: "Mưa tuyết dày",
    95: "Có giông",
    96: "Giông kèm mưa đá nhẹ",
    99: "Giông kèm mưa đá",
}

_VN_PREFIX_RE = re.compile(
    r"^(?:thành phố|thanh pho|tp\.?|tỉnh|tinh|quận|quan|huyện|huyen|thị xã|thi xa|thị trấn|thi tran)\s+",
    flags=re.IGNORECASE,
)

_VN_ALIASES: dict[str, str] = {
    "hcm": "Ho Chi Minh City",
    "tp hcm": "Ho Chi Minh City",
    "tphcm": "Ho Chi Minh City",
    "sai gon": "Ho Chi Minh City",
    "saigon": "Ho Chi Minh City",
    "ho chi minh": "Ho Chi Minh City",
    "ha noi": "Hanoi",
    "da nang": "Da Nang",
    "hai phong": "Haiphong",
    "can tho": "Can Tho",
    "vung tau": "Vung Tau",
    "ba ria vung tau": "Vung Tau",
    "da lat": "Da Lat",
    "phu quoc": "Phu Quoc",
    "sapa": "Sa Pa",
    "dong nai": "Bien Hoa",
    "binh duong": "Thu Dau Mot",
    "lam dong": "Da Lat",
    "khanh hoa": "Nha Trang",
    "thua thien hue": "Hue",
}

_VN_HINT_TERMS = set(_VN_ALIASES.keys()) | {
    "hanoi",
    "vietnam",
    "nha trang",
    "dong nai",
    "binh duong",
    "hue",
    "quy nhon",
    "buon ma thuot",
    "bien hoa",
    "thu dau mot",
    "long an",
    "tay ninh",
    "an giang",
    "kien giang",
    "nghe an",
    "thanh hoa",
    "quang ninh",
    "ha long",
}


def _strip_vn_accents(text: str) -> str:
    replaced = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _build_geo_candidates(city: str) -> tuple[list[str], bool]:
    raw = " ".join(city.strip().split())
    stripped = _VN_PREFIX_RE.sub("", raw).strip()
    cleaned = stripped if stripped and not stripped.isdigit() else raw
    ascii_raw = _strip_vn_accents(raw)
    ascii_clean = _strip_vn_accents(cleaned)
    lower_clean = re.sub(r"[-_.,]+", " ", ascii_clean).strip().lower()
    lower_clean = " ".join(lower_clean.split())

    is_vn = (raw != ascii_raw) or (raw != stripped) or (lower_clean in _VN_HINT_TERMS)

    candidates: list[str] = []
    if lower_clean in _VN_ALIASES:
        candidates.append(_VN_ALIASES[lower_clean])
    for cand in (cleaned, ascii_clean, raw, ascii_raw):
        if cand and cand not in candidates:
            candidates.append(cand)
    return candidates, is_vn


def _format_geo_name(item: dict) -> str:
    name = item.get("name", "")
    admin1 = item.get("admin1", "")
    country = item.get("country", "")
    parts = [p for p in (name, admin1 if admin1 and admin1 != name else "", country) if p]
    return ", ".join(parts)


def _aqi_level(us_aqi: float | int | None) -> str:
    if us_aqi is None:
        return "Không rõ"
    val = float(us_aqi)
    if val <= 50:
        return "Tốt (không khí sạch, an toàn hoạt động ngoài trời)"
    if val <= 100:
        return "Trung bình (chấp nhận được, người quá nhạy cảm nên lưu ý)"
    if val <= 150:
        return "Kém cho nhóm nhạy cảm (trẻ em, người lớn tuổi, người bệnh hô hấp nên hạn chế vận động mạnh ngoài trời)"
    if val <= 200:
        return "Có hại cho sức khỏe (nên đeo khẩu trang chống bụi mịn và hạn chế ra ngoài lâu)"
    if val <= 300:
        return "Rất có hại cho sức khỏe (nên ở trong nhà, tránh hoạt động ngoài trời)"
    return "Nguy hại (cảnh báo khẩn cấp, tuyệt đối tránh ra ngoài)"


async def resolve_ct(client: httpx.AsyncClient, city: str) -> tuple[float, float, str] | None:
    key = " ".join(city.strip().lower().split())
    if not key:
        return None
    if key in geo_cache:
        return geo_cache[key]

    candidates, is_vn = _build_geo_candidates(city)

    for cand in candidates:
        res = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": cand, "count": 5, "language": "en"},
        )
        res.raise_for_status()
        results = res.json().get("results") or []
        if not results:
            continue

        chosen = results[0]
        if is_vn:
            vn_results = [item for item in results if item.get("country_code") == "VN"]
            if vn_results:
                chosen = max(vn_results, key=lambda item: item.get("population") or 0)

        resolved = (float(chosen["latitude"]), float(chosen["longitude"]), _format_geo_name(chosen))
        geo_cache[key] = resolved
        return resolved

    # Fallback: OpenStreetMap Nominatim cho cac dia danh/tinh/quan Viet Nam nho
    raw_query = " ".join(city.strip().split())
    nom_query = (
        f"{raw_query}, Vietnam"
        if is_vn and "vietnam" not in _strip_vn_accents(raw_query).lower()
        else raw_query
    )
    nom_res = await client.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": nom_query, "format": "json", "limit": 1, "accept-language": "vi,en"},
        headers={"User-Agent": "WeatherChatbot/1.0"},
    )
    if nom_res.status_code == 200:
        items = nom_res.json()
        if items:
            item = items[0]
            display = item.get("display_name", candidates[0]).split(",")[0].strip()
            resolved = (float(item["lat"]), float(item["lon"]), display)
            geo_cache[key] = resolved
            return resolved

    return None


class CityInput(BaseModel):
    city: str = Field(description="Tên thành phố, tỉnh hoặc địa điểm, ví dụ: 'Đồng Nai', 'Hà Nội', 'Ho Chi Minh City'")


class ForecastInput(BaseModel):
    city: str = Field(description="Tên thành phố, tỉnh hoặc địa điểm, ví dụ: 'Đà Nẵng', 'Hà Nội'")
    days: int = Field(
        default=3,
        ge=1,
        le=7,
        description="Số ngày cần dự báo (từ 1 đến 7 ngày)",
    )


class HourlyForecastInput(BaseModel):
    city: str = Field(description="Tên thành phố, tỉnh hoặc địa điểm, ví dụ: 'TP.HCM', 'Đồng Nai'")
    hours: int = Field(
        default=24,
        ge=3,
        le=48,
        description="Số giờ sắp tới cần dự báo (từ 3 đến 48 giờ)",
    )


@tool("get_current_weather", args_schema=CityInput)
async def get_current_weather(city: str) -> str:
    """Lấy thời tiết hiện tại chi tiết (nhiệt độ, độ ẩm, lượng mưa, mây, gió/gió giật, UV tối đa, bình minh/hoàng hôn)."""
    cache_key = f"current:{city.strip().lower()}"
    if cache_key in weather_cache:
        return weather_cache[cache_key]

    try:
        client = _get_http_client()
        geo = await resolve_ct(client, city)
        if not geo:
            return f"Không tìm thấy địa điểm '{city}'. Hãy kiểm tra lại tên tỉnh/thành phố."

        lat, lon, name = geo
        res = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": (
                    "temperature_2m,apparent_temperature,relative_humidity_2m,"
                    "precipitation,rain,cloud_cover,wind_speed_10m,wind_gusts_10m,"
                    "weather_code,is_day"
                ),
                "daily": "uv_index_max,sunrise,sunset",
                "forecast_days": 1,
                "timezone": "auto",
            },
        )
        res.raise_for_status()
        payload = res.json()
        cur = payload["current"]
        daily = payload.get("daily", {})

        desc = WMO_CODES.get(cur["weather_code"], f"Mã thời tiết {cur['weather_code']}")
        day_label = "Ban ngày" if cur.get("is_day", 1) else "Ban đêm"
        uv_max = (daily.get("uv_index_max") or [None])[0]
        sunrise = ((daily.get("sunrise") or [""])[0] or "")[-5:]
        sunset = ((daily.get("sunset") or [""])[0] or "")[-5:]

        extras = []
        if uv_max is not None:
            extras.append(f"UV tối đa hôm nay {uv_max}")
        if sunrise and sunset:
            extras.append(f"mặt trời mọc {sunrise} / lặn {sunset}")
        extra_str = f", {', '.join(extras)}" if extras else ""

        result = (
            f"Thời tiết hiện tại tại {name} ({day_label}): {desc}, "
            f"nhiệt độ {cur['temperature_2m']}°C (cảm giác như {cur['apparent_temperature']}°C), "
            f"độ ẩm {cur['relative_humidity_2m']}%, mây che phủ {cur.get('cloud_cover', 0)}%, "
            f"lượng mưa {cur.get('precipitation', 0)} mm, "
            f"gió {cur['wind_speed_10m']} km/h (giật {cur.get('wind_gusts_10m', 0)} km/h)"
            f"{extra_str}."
        )
        weather_cache[cache_key] = result
        return result

    except httpx.TimeoutException:
        return "API thời tiết phản hồi quá chậm (timeout). Vui lòng thử lại sau."
    except httpx.HTTPError as e:
        return f"Lỗi kết nối tới dịch vụ thời tiết: {e}"


@tool("get_weather_forecast", args_schema=ForecastInput)
async def get_weather_forecast(city: str, days: int = 3) -> str:
    """Lấy dự báo thời tiết theo từng ngày (1–7 ngày) gồm nhiệt độ, lượng mưa, xác suất mưa, gió và UV."""
    cache_key = f"forecast:{city.strip().lower()}:{days}"
    if cache_key in weather_cache:
        return weather_cache[cache_key]

    try:
        client = _get_http_client()
        geo = await resolve_ct(client, city)
        if not geo:
            return f"Không tìm thấy địa điểm '{city}'."

        lat, lon, name = geo
        res = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_sum,precipitation_probability_max,"
                    "uv_index_max,wind_speed_10m_max"
                ),
                "forecast_days": days,
                "timezone": "auto",
            },
        )
        res.raise_for_status()
        daily = res.json()["daily"]

        lines = [f"Dự báo thời tiết {days} ngày tới tại {name}:"]
        for i in range(len(daily["time"])):
            code = daily["weather_code"][i]
            desc = WMO_CODES.get(code, f"Mã thời tiết {code}")
            rain_sum = daily.get("precipitation_sum", [0])[i]
            rain_prob = daily.get("precipitation_probability_max", [0])[i]
            uv_max = daily.get("uv_index_max", [None])[i]
            wind_max = daily.get("wind_speed_10m_max", [None])[i]

            uv_part = f", UV {uv_max}" if uv_max is not None else ""
            wind_part = f", gió tối đa {wind_max} km/h" if wind_max is not None else ""
            lines.append(
                f"- {daily['time'][i]}: {desc}, "
                f"{daily['temperature_2m_min'][i]}°C – {daily['temperature_2m_max'][i]}°C, "
                f"mưa {rain_sum} mm ({rain_prob}%){wind_part}{uv_part}"
            )

        result = "\n".join(lines)
        weather_cache[cache_key] = result
        return result

    except httpx.TimeoutException:
        return "API dự báo thời tiết bị timeout. Vui lòng thử lại sau."
    except httpx.HTTPError as e:
        return f"Lỗi khi lấy dự báo thời tiết: {e}"


@tool("get_hourly_forecast", args_schema=HourlyForecastInput)
async def get_hourly_forecast(city: str, hours: int = 24) -> str:
    """Lấy dự báo thời tiết theo từng giờ (3–48 giờ tới) để biết sáng/trưa/chiều/tối lúc nào mưa hoặc nắng."""
    cache_key = f"hourly:{city.strip().lower()}:{hours}"
    if cache_key in weather_cache:
        return weather_cache[cache_key]

    try:
        client = _get_http_client()
        geo = await resolve_ct(client, city)
        if not geo:
            return f"Không tìm thấy địa điểm '{city}'."

        lat, lon, name = geo
        res = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "weather_code",
                "hourly": "temperature_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m",
                "forecast_days": 3,
                "timezone": "auto",
            },
        )
        res.raise_for_status()
        payload = res.json()
        hourly = payload["hourly"]
        times: list[str] = hourly["time"]
        cur_hour_prefix = payload["current"]["time"][:13]

        start_idx = 0
        for idx, t in enumerate(times):
            if t[:13] >= cur_hour_prefix:
                start_idx = idx
                break

        end_idx = min(start_idx + hours, len(times))
        step = 2 if hours > 24 else 1

        lines = [f"Dự báo theo giờ ({hours} giờ tới) tại {name}:"]
        for i in range(start_idx, end_idx, step):
            code = hourly["weather_code"][i]
            desc = WMO_CODES.get(code, f"Mã {code}")
            t_label = times[i].replace("T", " ")
            lines.append(
                f"- {t_label}: {desc}, {hourly['temperature_2m'][i]}°C, "
                f"mưa {hourly['precipitation'][i]} mm ({hourly['precipitation_probability'][i]}%), "
                f"gió {hourly['wind_speed_10m'][i]} km/h"
            )

        result = "\n".join(lines)
        weather_cache[cache_key] = result
        return result

    except httpx.TimeoutException:
        return "API dự báo theo giờ bị timeout. Vui lòng thử lại sau."
    except httpx.HTTPError as e:
        return f"Lỗi khi lấy dự báo theo giờ: {e}"


@tool("get_air_quality", args_schema=CityInput)
async def get_air_quality(city: str) -> str:
    """Lấy chỉ số chất lượng không khí (US AQI, bụi mịn PM2.5, PM10, O3, NO2, UV hiện tại) tại một địa điểm."""
    cache_key = f"aqi:{city.strip().lower()}"
    if cache_key in weather_cache:
        return weather_cache[cache_key]

    try:
        client = _get_http_client()
        geo = await resolve_ct(client, city)
        if not geo:
            return f"Không tìm thấy địa điểm '{city}'."

        lat, lon, name = geo
        res = await client.get(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "us_aqi,european_aqi,pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,ozone,uv_index",
                "timezone": "auto",
            },
        )
        res.raise_for_status()
        cur = res.json()["current"]
        us_aqi = cur.get("us_aqi")
        rating = _aqi_level(us_aqi)

        result = (
            f"Chất lượng không khí tại {name}: US AQI = {us_aqi} ({rating}). "
            f"Bụi mịn PM2.5 = {cur.get('pm2_5')} µg/m³, PM10 = {cur.get('pm10')} µg/m³, "
            f"Ozone (O₃) = {cur.get('ozone')} µg/m³, NO₂ = {cur.get('nitrogen_dioxide')} µg/m³, "
            f"chỉ số UV hiện tại = {cur.get('uv_index')}."
        )
        weather_cache[cache_key] = result
        return result

    except httpx.TimeoutException:
        return "API chất lượng không khí bị timeout. Vui lòng thử lại sau."
    except httpx.HTTPError as e:
        return f"Lỗi khi lấy dữ liệu chất lượng không khí: {e}"


WEATHER_TOOLS = [
    get_current_weather,
    get_weather_forecast,
    get_hourly_forecast,
    get_air_quality,
]
