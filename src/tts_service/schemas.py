"""Pydantic models for TTS API requests and responses."""

from typing import List, Optional
from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    """TTS synthesis request."""

    text: str = Field(
        ...,
        description="要合成的文本内容",
        min_length=1,
        max_length=5000,
    )
    lang: str = Field(
        default="a",
        description="语种代码: a=美式英语, b=英式英语, e=西班牙语, f=法语, h=印地语, i=意大利语, j=日语, p=巴西葡萄牙语, z=中文普通话",
        pattern=r"^[abefhijpz]$",
    )
    voice: Optional[str] = Field(
        default=None,
        description="音色名称，不指定则使用该语种默认音色",
    )
    speed: float = Field(
        default=1.0,
        description="语速，1.0为正常语速，范围0.5-2.0",
        ge=0.5,
        le=2.0,
    )
    stream: bool = Field(
        default=False,
        description="是否流式返回音频",
    )
    engine: Optional[str] = Field(
        default=None,
        description="指定 TTS 引擎名称 (多引擎部署时使用)",
    )
    format: str = Field(
        default="wav",
        description="返回音频格式: wav 或 mp3",
        pattern=r"^(wav|mp3)$",
    )


class VoiceInfo(BaseModel):
    """Voice information."""

    name: str = Field(..., description="音色名称")
    lang: str = Field(..., description="语种代码")
    lang_name: str = Field(..., description="语种名称")


class VoicesResponse(BaseModel):
    """Response with available voices."""

    voices: List[VoiceInfo]
    default_voices: dict


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    device: str
    model_loaded: bool
    available_languages: List[str]
