"""
Tests of objects related to the entities in their fields by kinds of semantic
relationship.
"""

from __future__ import annotations

# %% Imports

import pytest

from krrood.formal_ontology.exceptions import (
    NoFieldAcceptsEntity,
    RelationshipFieldWithoutOwner,
    SeveralFieldsAcceptEntity,
    UnknownSemanticRelationshipField,
)
from krrood.formal_ontology.semantic_relationship import IsSemanticRelationship
from krrood.utils import recursive_subclasses

from ..dataset.semantic_relationships import (
    Appendix,
    EditedVolume,
    IsComponentRelationship,
    IsEditorialComponentRelationship,
    IsQualityRelationship,
    Language,
    Memo,
    Report,
    Section,
    Title,
)

# %% Fields of a kind of relationship


def test_the_fields_of_a_kind_of_relationship_are_the_fields_marked_with_it():
    """
    Only the fields marked with the kind of relationship asked about are returned.
    """
    fields = Report.semantic_relationship_fields(
        relationship_type=IsComponentRelationship
    )

    assert [wrapped_field.field.name for wrapped_field in fields] == [
        "title",
        "sections",
        "appendices",
    ]


# %% Related entities


def test_related_entities_are_those_of_the_kind_of_relationship_one_by_one():
    """
    The entities of list fields are returned one by one, and the entities of other kinds
    of relationship are left out.
    """
    title = Title(text="Results")
    introduction = Section(heading="Introduction")
    method = Section(heading="Method")
    report = Report(
        title=title,
        sections=[introduction, method],
        language=Language(name="English"),
    )

    assert report.related_entities(relationship_type=IsComponentRelationship) == [
        title,
        introduction,
        method,
    ]


def test_related_entities_leave_out_a_field_that_holds_nothing():
    """
    A single-valued field holding ``None`` contributes no entity.
    """
    introduction = Section(heading="Introduction")
    report = Report(sections=[introduction])

    assert report.related_entities(relationship_type=IsComponentRelationship) == [
        introduction
    ]


# %% Relating an entity


def test_an_entity_is_stored_in_the_single_field_that_accepts_it():
    """
    A single-valued field gets the entity as its value.
    """
    report = Report()
    title = Title(text="Results")

    report.add_component(component=title)

    assert report.title is title


def test_an_entity_is_appended_to_the_list_field_that_accepts_it():
    """
    A list field gets the entity appended.
    """
    introduction = Section(heading="Introduction")
    report = Report(sections=[introduction])
    method = Section(heading="Method")

    report.add_component(component=method)

    assert report.sections == [introduction, method]


def test_an_entity_several_fields_accept_is_refused():
    """
    An appendix is accepted by the appendices and, being a section, by the sections.
    """
    report = Report()

    with pytest.raises(SeveralFieldsAcceptEntity):
        report.add_component(component=Appendix(heading="Data"))


def test_a_field_name_chooses_among_the_fields_that_accept_an_entity():
    """
    Naming one of the fields that accept an entity stores it there.
    """
    report = Report()
    appendix = Appendix(heading="Data")

    report.add_component(component=appendix, field_name="appendices")

    assert report.appendices == [appendix]
    assert report.sections == []


def test_an_entity_no_field_accepts_is_refused():
    """
    A language is no component of a report.
    """
    report = Report()

    with pytest.raises(NoFieldAcceptsEntity):
        report.add_component(component=Language(name="English"))


def test_a_field_name_of_another_kind_of_relationship_is_refused():
    """
    The language is not a field of the component relationship.
    """
    report = Report()

    with pytest.raises(UnknownSemanticRelationshipField):
        report.add_component(component=Title(text="Results"), field_name="language")


# %% Owner classes


def test_a_class_owns_the_kinds_its_owner_classes_bind_or_default_to():
    """
    A report inherits the owner classes of components and of qualities without binding
    them, so it owns their default kinds; an edited volume binds a narrower kind.
    """
    assert Report.owned_relationship_types() == [
        IsComponentRelationship,
        IsQualityRelationship,
    ]
    assert EditedVolume.owned_relationship_types() == [IsEditorialComponentRelationship]


def test_a_class_whose_marked_fields_are_all_owned_passes_the_check():
    IsSemanticRelationship.check_each_marked_field_has_an_owner_class(clazz=Report)


def test_a_field_whose_kind_the_class_owns_no_owner_class_of_is_refused():
    """
    A memo marks its language field without inheriting the owner class of qualities.
    """
    with pytest.raises(RelationshipFieldWithoutOwner):
        IsSemanticRelationship.check_each_marked_field_has_an_owner_class(clazz=Memo)


def test_a_field_broader_than_the_kind_its_owner_class_binds_is_refused():
    """
    An edited volume owns only editorial components, but marks its title as a component
    of any kind.
    """
    with pytest.raises(RelationshipFieldWithoutOwner):
        IsSemanticRelationship.check_each_marked_field_has_an_owner_class(
            clazz=EditedVolume
        )


# %% Admitted categories


@pytest.mark.parametrize(
    "relationship_type",
    recursive_subclasses(IsSemanticRelationship),
    ids=lambda relationship_type: relationship_type.__qualname__,
)
def test_a_narrower_kind_admits_only_relata_its_broader_kind_admits(
    relationship_type: type[IsSemanticRelationship],
):
    """
    Whatever a narrower kind relates, its broader kind relates too, so a field of the
    narrower kind can stand wherever one of the broader kind is expected.
    """
    [broader_type] = [
        base
        for base in relationship_type.__bases__
        if issubclass(base, IsSemanticRelationship)
    ]
    for relata in relationship_type.admitted_relata:
        assert any(
            issubclass(relata.owner_category, broader.owner_category)
            and issubclass(relata.related_category, broader.related_category)
            for broader in broader_type.admitted_relata
        )
