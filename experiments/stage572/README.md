# Stage 572 — Share equal columns for unobserved successors

Run `python compact572.py`. Every never-observed successor starts with the same unigram pseudocount. At each longer suffix these IDs receive the same scaling and no added count. Their probabilities therefore agree with one another within each row, although the common value can vary between rows. Store one representative, choosing the lowest such ID and sorting all representatives to preserve first-maximum tie breaking.

Store 539 observed successors plus one shared column. The 2048-entry expansion map and all numeric arrays take 121061944 bytes (115.45 MiB), down 73.52% from Stage 571. The same exclusions apply. Construct the packed arrays directly from training counts. Verify all 27865 expanded rows and winning IDs against the original ROM, then replay both gates on both evaluation sets. No probability or gate differences occurred.
