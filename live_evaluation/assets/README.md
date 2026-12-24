# Preparation-screen fixture

`ready_panel.png` is a lossless central-panel crop of the user-provided
671×1262 preparation screenshot from October 27, 2026. Its original-pixel crop
box is `(72, 408, 595, 849)`, yielding 523×441 pixels. It includes the preparation
description and start button but excludes both player avatars and the nickname.

Source screenshot SHA-256:
`c471809140624df901203aee1523345f01323a0d446d6e72b583c324a7a8dc03`.
The button center in crop coordinates is approximately `(263, 399)`.
This coordinate is transformed by the matched panel position and scale;
it is never used as an absolute screen click location.

This sample verifies only preparation-page detection and approximate button
localization. It contains no piece examples and provides no evidence that
real-game pieces, animations, private capture feedback, clocks, or outcomes
have been recognized. Piece recognition starts without samples and returns
`?` until the user explicitly labels actual per-square crops.

Recorded piece templates belong in a user/session template directory, not in
this asset folder. ASCII numeric filename prefixes preserve upper/lowercase
piece labels on case-insensitive Windows filesystems.

## Player-side and orientation crops

`avatar-border-red.png` and `avatar-border-black.png` retain only four thin
RGBA perimeter strips from the upper opponent and lower local-player avatar
borders in the user-supplied 816×1516 screenshot from October 27, 2026.
All avatar interior pixels are transparent and zeroed; no nickname is included.
The source SHA-256 is
`94403617b07c7b94e7a4fdd9fc8775221dceb4353f85dfa66fcd2faa5e7173a5`.
Reference client crop boxes are `(23,90,135,202)` and `(683,1384,795,1496)`.
Each crop has 1,472 nontransparent border pixels.

`side_borders_black.png` is a redacted regression fixture: those border strips
are pasted at their original positions on a flat background. The board,
avatars, clocks, names and all other source content are absent. The lower
border is black and the upper border is red. Tests synthesize red-local,
scaled, missing and conflicting-border variants. Runtime evidence stores the
eight border strips, never the full player areas.

`king-red-glyph.png` and `king-black-glyph.png` are 48×48 public glyph crops
from the same screenshot, at `(384,377,432,425)` and `(384,1162,432,1210)`.
They determine board orientation independently of player side. Neither
glyphs nor board orientation can identify which player owns a side.

The real source is one black-local game already one move past its initial
position. These are calibration fixtures, not independent accuracy samples
or proof of an automatically tracked full game. A red-local game on a fresh
screen and more themes/layouts remain to be validated.

## OCR and flat-cover regressions (October 28, 2026)

`glyph-wood-rim.png` contains three 160×160 public piece crops (兵, 士, 車)
from the user's 14:43 screenshot. It excludes all player and application UI.
These are character preprocessing regressions, not PieceTemplateBank samples.

`flat-covered-opening.png` is a 762×847 board-only crop at
`(245,555,1007,1402)` from the user's 15:02 Mistboard screenshot (2500×1460).
It includes brown/red and green/black covered pieces, the two visible kings,
and the visible 傌 after red's `a3a4N`. No avatar, nickname, account ID,
browser chrome, URL, or opponent label is included.

`highlighted-empty-cross.png` is the 24×24 central grid crossing at a3 from
that screenshot resized to 80%. The highlighted empty source square must not
be mistaken for a covered piece. This is an antialiasing regression.

These user-reported failure examples are development/regression samples;
they do not establish accuracy on independent platforms or complete games.

## Traditional radical glyph regression (October 28, 2026)

`glyph-traditional-radical.png` contains two 160×160 public glyph crops,
俥 and 傌. It excludes all player and application UI. The left crop comes
from `(432,485,481,535)` in the 927×1100 saved startup thumbnail
`000003-startup-context-b2a3eeb41c.png` (SHA-256
`a994fa5ee0eae777a6d2250c4c9a29eaa794d9f06eded6679b344d56f840807e`).
The right crop comes from `(404,405,458,459)` in the 862×959 board-only
frame `000005-observation-fe62c14d16.png` (SHA-256
`e608eae92dace1fe2ec4d9ca446e717125b66b001cc2ecd8215abd6b2ca0bafe`).
Both are resized with bicubic interpolation.

PaddleOCR reads the left glyph as 倬 (not a chess glyph) and the right
as 馬 at about 0.877. The regression checks visual fallback for the rook,
moderate-score acceptance for the horse, and reuse on the exact fresh crop.
It is a two-character development example, not an independent accuracy study.

`highlighted-double-cross.png` is the 34×34 empty e3 centre crop
`(414,319,448,353)` from the same board-only frame. Its highlighted paired
grid lines must be recognized as an empty intersection, independently of
the adjacent horse/rook glyph.

## Highlighted home-rank source (October 28, 2026)

`highlighted-edge-opening.png` is a 622×691 board-only crop at
`(145,337,767,1028)` from the 927×1100 saved startup thumbnail
`000002-startup-context-69c5052d24.png` (SHA-256
`6ed7cfd21f59f3249c6991e6f5f0aee9a57820d694556c38bff1f11694d36441`).
It shows red's `h0g2A`, red at the top, and the highlighted empty h0.
No nickname, avatar or account ID is included. `highlighted-edge-centre.png`
is the 24×24 h0 crop at `(236,358,260,382)` from the same thumbnail.

The visible T-shaped grid stops at the outer rank. Treating it as an
interior four-way cross caused the empty h0 to become a black covered piece.
Tests cover the real crop, rotated edge directions, 80%/100%/125% board
scales, 180-degree orientation, fresh-screen matching and snapshot validation.
These are development regressions from the reported incident.

## Large rims, riverbanks and white markers (October 28, 2026)

`large-piece-snapshot.png` preserves the 1276×1514 client size from the
user's 18:35 screenshot, cropped at `(2,0,1278,1514)`. Only the board rectangle
`(199,368,1058,1323)` in those client coordinates is retained; everything
outside it is replaced with a flat background. No player or browser UI remains.
The original screenshot SHA-256 is
`fd50715b18d1cb78dffed12626291926695018b3f8eadf6e3c5810d47b267b48`.
It shows `g0e2N c6c5p i3i4R`, red at the top. Independent synthetic grids
test the formerly rejected pitch/radius ratio; this real crop tests the
reported board and fresh recognition, not a separate accuracy holdout.

The wooden examples come from local session `20261028T112509-85981e9a8a`,
whose original `events.jsonl` SHA-256 is
`b8bf6da0a503df31c1132a30399d747fbfd2856a3621a1c5e64c65fa9d4f2dd8`.
They retain only board pixels and contain no player, account or application UI:

| Asset | Native dimensions | Source |
| --- | --- | --- |
| `wooden-marker-board.png` | 504×561 | Event 2 startup thumbnail, board only; `i3i4N e6e5p`, red at bottom |
| `riverbank-empty-t.png` | 20×20 | Event 2, empty g4 centre |
| `white-marker-river.png` | 24×24 | Event 14, empty g5 with a white marker |
| `white-marker-cross.png` | 22×22 | Event 24, empty h3 with a white marker |
| `wood-covered-centre.png` | 24×24 | Event 19, actual blank covered face at a7; negative empty-grid example |

The regressions require visible dark grid support beneath white overlays.
An obscured grid stays unknown; a blank covered face must not become empty.
These are reported-incident development samples. Successful replay of the
opening board does not establish continuous full-game or cross-platform accuracy.

`white-marker-home-rank.png` (72×24) concatenates three native 24×24 empty
home-rank patches from session `20261114T085523-445c0ff324`: event 34 h9,
event 53 b9 and event 83 g9, in that order. Each patch uses the recorded grid
centre and radius `round(min(file_spacing, rank_spacing) * .175)` in the saved
board crop. Only board pixels are included. These small white rings were not
detected as piece-sized circles, and their bright centres failed the empty
square colour check. Tests exercise that path in both board orientations;
the existing covered-face and obscured-grid checks remain negative examples.

`riverbank-marker-context.png` (200×40) contains five native 40×40 board
patches, using radius `round(min(file_spacing, rank_spacing) * .28)`:

| Strip index | Session / event | Square | Visible content |
| --- | --- | --- | --- |
| 0 | `20261114T092412-4799fc6dd0` / 240 | g5 | Empty riverbank with a white ring |
| 1 | `20261114T092900-3aa333b6f6` / 59 | g5 | Empty riverbank with a white ring |
| 2 | `20261114T092900-3aa333b6f6` / 61 | g5 | The same empty square with a green legal-move dot |
| 3 | `20261114T092412-4799fc6dd0` / 240 | i0 | Actual red covered face |
| 4 | `20261114T092412-4799fc6dd0` / 240 | b7 | Actual black covered face |

Only board pixels are included. Tests require the grid outside the marker
centre to establish emptiness in both orientations, while preserving actual
covered faces. These are incident regression samples from the same game
across application restarts.

## Sparse endgame (October 29, 2026)

`sparse-wooden-endgame.png` is the board-only crop `(6,266,581,910)` of
session `20261029T083330-62f3f1e9e1`, event 2's startup context. The source
thumbnail SHA-256 is
`5ce8cc58fd616021e905e09f94414b5e859178276f3395b681f233d3e6af2729`.
The crop is 575×644 pixels, excludes avatars, nicknames and captured-piece UI,
and shows sixteen pieces with red at the top and the red king away from home.

This is a development regression for sparse-grid localization, moved-king
orientation and empty perimeter squares. Resizing, synthetic two-piece boards
and an upright-glyph board flip are transformations, not independent games.
