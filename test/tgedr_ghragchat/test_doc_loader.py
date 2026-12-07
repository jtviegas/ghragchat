"""Tests for document loading utilities."""

from types import SimpleNamespace
from unittest.mock import Mock

from tgedr_ghragchat import doc_loader


def test_load_lists_and_gets_documents_from_configured_source(monkeypatch) -> None:
    """Pass the requested source context and target to the configured source."""
    source = Mock()
    source.list.return_value = ["document.md"]
    settings = SimpleNamespace(source_impl="tests.fake_source.FakeSource")
    monkeypatch.setattr(doc_loader, "Settings", lambda: settings)
    load_source = Mock(return_value=lambda: source)
    monkeypatch.setattr(doc_loader.UtilsReflection, "load_subclass_from_module", load_source)
    loader = doc_loader.DocLoader()

    loader.load("input", "output")

    load_source.assert_called_once_with("tests.fake_source", "FakeSource", doc_loader.Source)
    source.list.assert_called_once_with(context={"source": "input", "suffix": ".md"})
    source.get.assert_called_once_with({"files": ["document.md"], "target": "output"})


def test_load_uses_requested_suffix(monkeypatch) -> None:
    """Pass a non-default suffix to source listing."""
    source = Mock()
    settings = SimpleNamespace(source_impl="tests.fake_source.FakeSource")
    monkeypatch.setattr(doc_loader, "Settings", lambda: settings)
    monkeypatch.setattr(
        doc_loader.UtilsReflection,
        "load_subclass_from_module",
        Mock(return_value=lambda: source),
    )
    loader = doc_loader.DocLoader()

    loader.load("input", "output", suffix=".pdf")

    source.list.assert_called_once_with(context={"source": "input", "suffix": ".pdf"})
    source.get.assert_called_once_with({"files": source.list.return_value, "target": "output"})



def test_source_uses_default_implementation_and_caches_instance(monkeypatch) -> None:
    """Use the built-in source when none is configured and cache the loaded instance."""
    source_instance = Mock()
    monkeypatch.setattr(doc_loader, "Settings", lambda: SimpleNamespace(source_impl=None))
    load_source = Mock(return_value=lambda: source_instance)
    monkeypatch.setattr(doc_loader.UtilsReflection, "load_subclass_from_module", load_source)
    loader = doc_loader.DocLoader()

    assert loader._source() is source_instance
    assert loader._source() is source_instance
    load_source.assert_called_once_with(
        "tgedr_dataops.source.local_fs_file_source", "LocalFsFileSource", doc_loader.Source,
    )
