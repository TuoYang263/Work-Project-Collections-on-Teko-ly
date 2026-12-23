# Diagram sources

These Graphviz files describe the V2.0 implementation, not final release
certification. Regenerate the SVGs from this directory:

```bash
neato -n2 -Tsvg system-architecture.dot -o ../images/system-architecture.svg
dot -Tsvg refresh-lifecycle.dot -o ../images/refresh-lifecycle.svg
dot -Tsvg controlled-cd.dot -o ../images/controlled-cd.svg
```

The architecture diagram follows the data path. Dashed arrows show a control
or acknowledgment relationship. The refresh diagram shows the successful
candidate path and the general recovery rule; it does not enumerate every
failure transition. Application release is shown separately.
