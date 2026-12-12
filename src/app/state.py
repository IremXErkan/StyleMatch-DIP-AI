"""Session state shared by all screens: settings, wardrobe and current photo."""

from __future__ import annotations

from dataclasses import dataclass, replace

import streamlit as st

from services import Settings
from stylematch.wardrobe.store import InMemoryStore, WardrobeStore


@dataclass(frozen=True)
class PhotoSource:
    kind: str          # "sample" | "upload" | "camera"
    name: str          # sample title or file name
    data: bytes

    @property
    def label(self) -> str:
        return {"sample": "Sample", "upload": "Upload", "camera": "Camera"}[self.kind]


def settings() -> Settings:
    return st.session_state.setdefault("settings", Settings())


def update_settings(**changes) -> None:
    st.session_state["settings"] = replace(settings(), **changes)


def reset_settings() -> None:
    st.session_state["settings"] = Settings()


def wardrobe() -> WardrobeStore:
    return st.session_state.setdefault("wardrobe", InMemoryStore())


def photo(page: str) -> PhotoSource | None:
    return st.session_state.get(f"photo_{page}")


def set_photo(page: str, source: PhotoSource | None) -> None:
    st.session_state[f"photo_{page}"] = source
