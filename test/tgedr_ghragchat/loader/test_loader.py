"""Unit tests for the loader module."""

from unittest.mock import Mock

import pytest

from tgedr_ghragchat.loader import impl_docfile


# ruff: noqa: SLF001


def test_load_lists_and_gets_documents_from_configured_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass the requested source context and target to the configured source."""
    source = Mock()
    source.list.return_value = ["document.md"]
    load_source = Mock(return_value=lambda: source)
    monkeypatch.setattr(impl_docfile.UtilsReflection, "load_subclass_from_module", load_source)
    doc_loader = impl_docfile.ImplDocFile("tests.fake_source.FakeSource")

    doc_loader.load("input", "output")

    load_source.assert_called_once_with("tests.fake_source", "FakeSource", impl_docfile.Source)
    source.list.assert_called_once_with(context={"source": "input", "suffix": ".md"})
    source.get.assert_called_once_with({"files": ["document.md"], "target": "output"})


def test_load_uses_requested_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass a non-default suffix to source listing."""
    source = Mock()

    monkeypatch.setattr(
        impl_docfile.UtilsReflection,
        "load_subclass_from_module",
        Mock(return_value=lambda: source),
    )
    doc_loader = impl_docfile.ImplDocFile("tests.fake_source.FakeSource")

    doc_loader.load("input", "output", suffix=".pdf")

    source.list.assert_called_once_with(context={"source": "input", "suffix": ".pdf"})
    source.get.assert_called_once_with({"files": source.list.return_value, "target": "output"})


def test_source_uses_default_implementation_and_caches_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the built-in source when none is configured and cache the loaded instance."""
    source_instance = Mock()
    load_source = Mock(return_value=lambda: source_instance)
    monkeypatch.setattr(impl_docfile.UtilsReflection, "load_subclass_from_module", load_source)
    doc_loader = impl_docfile.ImplDocFile()

    assert doc_loader._source() is source_instance
    assert doc_loader._source() is source_instance
    load_source.assert_called_once_with(
        "tgedr_dataops.source.local_fs_file_source",
        "LocalFsFileSource",
        impl_docfile.Source,
    )


def test_loader_is_abstract() -> None:
    """The base loader cannot be instantiated without implementing load."""
    with pytest.raises(TypeError):
        impl_docfile.Loader()
