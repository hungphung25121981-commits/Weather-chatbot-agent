import httpx
from cachetools import TTLCache
from langchain_core.tools import tool
from pydantic import BaseModel, Field 
from weather_chatbot.config import get_settings


settings=get_settings()
#Create cache o day 
geo_cache: TTLCache= TTLCache(maxsize=256,ttl=86400)
weather_cache: TTLCache= TTLCache(maxsize=settings.weather_cache_maxsize,
                                  ttl=settings.weather_cache_ttl_sec)

# theo quy ước chuẩn quốc tế (Open-Meteo WMO Weather interpretation codes)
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

async def resolve_ct(client: httpx.AsyncClient,city: str)-> tuple[float,float,str]|None:
    key=city.strip().lower()
    if key in geo_cache:
        return geo_cache[key] 
    
    res= await client.get("https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en"})
    # ktra request (200,404,500,vv)
    res.raise_for_status()
    result=res.json().get("results")

    if not result:
        return None

    item=result[0]
    resolved = (item["latitude"], item["longitude"], item["name"])
    geo_cache[key] = resolved
    return resolved


class CurrentWeatherInput(BaseModel):
    city: str = Field(description="Tên thành phố không dấu hoặc tiếng Anh, ví dụ: 'Ho Chi Minh City'")

class ForecastInput(BaseModel):
    city: str = Field(description="Tên thành phố, ví dụ: 'Da Nang', 'Hanoi'")
    days: int = Field(
        default=3,
        ge=1, 
        le=7,
        description="Số ngày cần dự báo (từ 1 đến 7 ngày)",
    )

@tool("get_current_weather",args_schema=CurrentWeatherInput)
async def get_current_weather(city: str)->str:
    """Lấy thông tin thời tiết hiện tại (nhiệt độ, độ ẩm, gió, tình trạng trời) của một thành phố."""
    cache_key = f"current:{city.strip().lower()}"
    if cache_key in weather_cache:
        return weather_cache[cache_key]
    
    try:
        async with httpx.AsyncClient(timeout=settings.weather_timeout_sec) as client:
            geo=await resolve_ct(client,city)
            if not geo:
                return f"Không tìm thấy thành phố '{city}'. Hãy kiểm tra lại tên địa danh."

            lat,lon,name=geo
            res = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
                    "timezone": "auto",
                },
            )
            res.raise_for_status()
            cur = res.json()["current"]
            desc = WMO_CODES.get(cur["weather_code"], f"Mã thời tiết {cur['weather_code']}")
            result = (
                f"Thời tiết hiện tại tại {name}: {desc}, "
                f"nhiệt độ {cur['temperature_2m']}°C (cảm giác như {cur['apparent_temperature']}°C), "
                f"độ ẩm {cur['relative_humidity_2m']}%, gió {cur['wind_speed_10m']} km/h."
            )
            weather_cache[cache_key] = result
            return result

    except httpx.TimeoutException:
        return "API thời tiết phản hồi quá chậm (timeout). Vui lòng thử lại sau."
    except httpx.HTTPError as e:
        return f"Lỗi kết nối tới dịch vụ thời tiết: {e}"

@tool("get_weather_forecast", args_schema=ForecastInput)
async def get_weather_forecast(city: str, days: int = 3) -> str:
    """Lấy dự báo thời tiết theo từng ngày (tối đa 7 ngày) cho một thành phố."""
    cache_key = f"forecast:{city.strip().lower()}:{days}"
    if cache_key in weather_cache:
        return weather_cache[cache_key]

    try:
        async with httpx.AsyncClient(timeout=settings.weather_timeout_sec) as client:
            geo = await resolve_ct(client, city)
            if not geo:
                return f"Không tìm thấy thành phố '{city}'."

            lat, lon, name = geo
            res = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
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
                lines.append(
                    f"- {daily['time'][i]}: {desc}, "
                    f"{daily['temperature_2m_min'][i]}°C – {daily['temperature_2m_max'][i]}°C, "
                    f"xác suất mưa {daily['precipitation_probability_max'][i]}%"
                )

            result = "\n".join(lines)
            weather_cache[cache_key] = result
            return result

    except httpx.TimeoutException:
        return "API dự báo thời tiết bị timeout. Vui lòng thử lại sau."
    except httpx.HTTPError as e:
        return f"Lỗi khi lấy dự báo thời tiết: {e}"


WEATHER_TOOLS = [get_current_weather, get_weather_forecast]