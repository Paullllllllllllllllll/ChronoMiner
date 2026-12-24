"""The example classifiers shipped in ``classifiers/``."""

from __future__ import annotations

from chronominer.common.classifiers import load_classifier, resolve_classifier
from chronominer.output.entries import entry_fields
from chronominer.spec import CLASSIFIERS_DIR, classifier_names, resolve_schema
from tests.test_example_schemas import EXPECTED

SHIPPED = {
    "chunk_kind": "chunk",
    "language": "chunk",
    "document_type": "document",
    "commodity_group": "entry",
    "occupation_sector": "entry",
    "cargo_class": "entry",
    "goods_category": "entry",
    "subject_class": "entry",
    "letter_topic": "entry",
}


def test_the_folder_holds_exactly_the_shipped_classifiers() -> None:
    assert sorted(classifier_names()) == sorted(SHIPPED)
    assert sorted(path.stem for path in CLASSIFIERS_DIR.glob("*.json")) == sorted(
        SHIPPED
    )


def test_every_shipped_classifier_loads_with_its_unit_and_known_fields() -> None:
    for name, unit in SHIPPED.items():
        classifier = load_classifier(resolve_classifier(name, CLASSIFIERS_DIR))
        assert (classifier.name, classifier.unit) == (name, unit)
        assert classifier.description.strip(), name
        if unit == "entry":
            assert classifier.schema in EXPECTED.values(), name
            schema = resolve_schema(classifier.schema or "")
            known = {field.name for field in entry_fields(schema.schema)}
            assert classifier.fields, name
            assert set(classifier.fields) <= known, name
