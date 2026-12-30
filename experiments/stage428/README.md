# Stage 428 — Sharing FIFO links with a free list

Run `python free428.py` here using Stage 422's Icarus and iCE40 routing
environment. The new allocator initializes every link on reset. Empty
records form a stack headed by first. The live FIFOs and returned slots
share the same next-pointer array. The number of free links is S minus
occupancy. The last free node's successor is ignored.

When issue and admission coincide, the incoming descriptor overwrites
the departing slot after its old ID and link are consumed. This leaves
the free list unchanged and limits the link array to one write per clock.
A singleton receiving a replacement retains its sole slot.

Both capacities passed the Stage 422 interface traces, including 4,695
full exchanges at 12 slots and 2,759 at 24. Three HX8K CT256 routes per
capacity used automatic pins, zero RAM blocks and a 50 MHz target.

| Slots | Bitmap cells | Free-list cells | Bitmap median MHz | Free-list median MHz |
|---|---:|---:|---:|---:|
| 12 | 571 | 590 | 60.70 | 57.24 |
| 24 | 965 | 999 | 59.21 | 54.37 |

Eager initialization increased cells and lowered median clock estimates.
Stage 429 removes the link reset. Stage 431 controls for the simultaneous
exchange policy, which also differs from the original bitmap.
