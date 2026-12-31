# Results of the independent checker

Network `weights/full/net.txt`, sha256 `18e5485187cf924295d03f86b924a02a3778dded4e7e8f3b86a2f4a34f5661ab`. 31 December 2026.
Everything is interval arithmetic with outward rounding: "wrong 0, undecided 0" means the real-number network is proved right on each case.

**All permutations of ten items** (`./build.sh OUT && OUT check10 ../weights/full/net.txt`, all 64 loops, every distinct power, plus one
random power of at least 2^63 per permutation). Run twice: by the checker's author, and again from a clean build in three shards.

| permutations | (permutation, distinct power) pairs | large-power pairs | wrong | undecided |
|---|---|---|---|---|
| 3,628,800 | 39,020,911 | 3,628,800 | 0 | 0 |

The first version (`weights/small`) passes the same check, with large powers drawn from 2^7 to 2^8 - 1.

**Sealed larger permutations**: see `SEALED.md`. 226 records, 6,268,576 items, 0 wrong, 0 undecided.

**Planted faults** (17 altered copies of the full network; 300 permutations of ten items and one case of a million items each): 6 caught at both
sizes, 5 only at a million items, and 6 proved still right on the tested cases. At a million items, two were proved wrong and nine undecided.
Ten items use only 4 of the 20 name bits, so the ten-item check alone cannot see faults in the other bits.

Limits: large powers are sampled in the ten-item check, and the file mode proves only the cases it is given. The Lean theorem covers the rest.

**Network `weights/seed201/net.txt`** (fixed recipe, 4,707 weights). Sample only: 3,363 random cases (3,300 of ten items, 60 of 100, 3 of 10,000), 69,000 items,
0 wrong and 0 undecided. The run over all permutations of ten items was stopped: the checker's shortcut does not close on this network, and plain
mode would need about 60 hours. It had covered 0.7% when it was stopped. Not scored on the sealed data. The Lean theorem covers all of these cases.

**Networks `weights/seed202`, `seed203`, `seed204`** (fixed recipe; 4,450, 4,702 and 4,515 weights). The same 3,363 cases: 69,000 items each, 0 wrong and
0 undecided on all three. No exhaustive ten-item run and no sealed scoring.
