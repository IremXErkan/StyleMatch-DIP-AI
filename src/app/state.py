"""Session state shared by all screens: settings, wardrobe and current photo."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import streamlit as st

from services import Settings
from stylematch.wardrobe.sqlite_store import SQLiteStore
from stylematch.wardrobe.store import InMemoryStore, WardrobeStore

log = logging.getLogger("stylematch.app")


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


def _open_store() -> WardrobeStore:
    """The SQLite wardrobe (kept between runs); session-only if the file can't be used."""
    try:
        return SQLiteStore()
    except Exception:  # noqa: BLE001 - e.g. read-only folder: the app still works
        log.exception("Could not open the wardrobe database, using a session-only wardrobe")
        return InMemoryStore()


def wardrobe() -> WardrobeStore:
    if "wardrobe" not in st.session_state:
        st.session_state["wardrobe"] = _open_store()
    return st.session_state["wardrobe"]


def photo(page: str) -> PhotoSource | None:
    return st.session_state.get(f"photo_{page}")


def set_photo(page: str, source: PhotoSource | None) -> None:
    st.session_state[f"photo_{page}"] = source
