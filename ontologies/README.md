# Architecture ontology

`ai-architecture.owl` is the project architecture ontology, bundled in the repository.
It preserves all 2,413 assertions from the original `assignment_1.owl` and adds
`rdfs:seeAlso` annotations pointing to checked external documentation. The annotation
report is in `documentation-links.json`; HTTP results describe the check at preparation
time and do not guarantee future availability.

The `https://example.org/ai-ml-architecture#` namespace identifies RDF entities. It
is not a documentation website. Renaming these identifiers to unrelated vendor or
Wikipedia URLs would change entity identities and could merge distinct resources.
Instead, MCP responses expose `documentation_urls`, and answer citations use those
links with the label "related documentation". An entity without a documentation
link is displayed as a name, rather than a clickable placeholder URL.

A component may link to its candidate technologies' documentation. That documentation
does not assert or independently verify our ontology's relationships. The original
IRI and exact RDF evidence remain available in API source metadata. Documentation
annotations are excluded from graph-context traversal to avoid connecting unrelated
components through a shared documentation URL.

The root `.env.example` selects this bundled ontology. Small test ontologies remain
in `examples/ontologies/`.
