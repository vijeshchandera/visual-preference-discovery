# Taste: learning a furniture aesthetic from reactions to pictures

**[Try the live demo](https://visual-preference-discovery.vercel.app)** · **[Watch the walkthrough](https://youtu.be/tXpV9NqSQRw)**

A working prototype. A person reacts to pictures of furniture and objects (pick from a grid, choose between two, yes or
no to one) and the system builds a picture of what they like, with no style labels and no questionnaire. It then
chooses pieces for them and shows its reading of their taste so they can check and correct it.

- 3,590 pieces from three museum open-access collections (all CC0)
- two image models, three preference engines, compared on simulated people
- a Next.js front end and a FastAPI engine; every answer returns in under 30 ms on a laptop CPU

## Run it

```sh
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
scripts/dev.sh                 # API on :8000, web on :3000 (first time: cd web && npm install)
```

`data/` holds the catalogue, the thumbnails and the saved embeddings, so nothing has to be downloaded or embedded to
run the demo. To rebuild them from nothing, see "Rebuilding the catalogue" at the end.

To run the tests: `pip install -r requirements-dev.txt && python -m pytest`.

## What a visit looks like

1. **Look widely.** Four grids of nine. The catalogue is divided into 36 visual clusters; the four grids show one
   piece from every cluster, so nothing can be missed because it was never shown.
2. **Narrow down.** Ten pairs. One of each pair comes from where the system thinks the person's taste is, the other
   from where it knows least.
3. **Refine.** One piece at a time. Seven in ten are the system's best guesses in regions it is still unsure of;
   three in ten are deliberately from unexplored regions.

The person can leave the guided flow and use any one kind of question. **Your picks** shows recommendations from
each of the three engines on the same answers. **Your taste** shows the likes gathered into separate tastes, words
read off each one, a map of the whole catalogue coloured by what the system expects, and lets the person take any
answer back.

## How it works

### Representing a piece

Every image is embedded once, offline, by two models run through onnxruntime on a CPU:

| Model | What it sees |
|---|---|
| CLIP ViT-B/16 | What a thing is and how it would be described; shares a space with text |
| DINOv2 ViT-B/14 | Shape, silhouette and surface, learned without any words |

Each is centred (museum photographs all share a "grey backdrop, one object" direction that otherwise dominates),
reduced to 64 dimensions by PCA, and the two are placed side by side. The engines work in that combined space.
CLIP's text side is used for one thing only: reading words back off a learned taste for the profile page. No word
ever decides what is shown.

### Three engines, one interface

All three take the same signals and answer the same four questions (`engine/engines.py`).

| Engine | Idea | Where it fails |
|---|---|---|
| **Rocchio** | One taste vector, moved towards likes and away from dislikes | Two unlike tastes average into a vector that is near neither |
| **Bayesian linear + Thompson sampling** | A linear model of taste with its uncertainty; shows what a plausible version of the taste would like most | Still one direction; slow to settle in 64 dimensions with 40 answers |
| **Hybrid** (the demo's default) | A Thompson-sampling bandit over the 36 clusters decides *where to look*. A kernel model scores each piece from the likes and dislikes *near it*, so separate tastes stay separate. Likes are grouped into tastes and recommendations are shared out between them | Needs the embedding's neighbourhoods to mean something; more settings |

What an answer is worth (`engine/session.py`): a yes is +1 and a no −1; the winner of a pair +1 and the loser −0.4
(it was only the lesser of two); a piece passed over in a grid −0.3 (it was seen beside eight others).

Recommendations are chosen one at a time with a penalty for resembling one already chosen (maximal marginal
relevance), which is the "Variety" slider.

### How settled it is

After each answer the system records what it would recommend. The progress bar is how many of its current top 20 it
would also have chosen five answers ago. It is low while every answer still changes its mind and high once the picks
stop moving. This is the convergence measure, and it needs no ground truth, so it works for a real person.

## Does it learn? Experiments

`python -m experiments.simulate` runs 48 simulated people through each engine for 40 interactions. None of them is
defined in the space the engines work in:

- **one**: likes pieces resembling one random piece (in a raw model space)
- **two**: likes pieces resembling either of two unlike pieces
- **facts**: likes a kind of thing from a period (say, seating from 1700–1800), or two such. No engine sees kind or date

Each overlooks 15% of what they would like and says yes to 2% of what they would not. A random piece is liked 6.9%
of the time. After 5, 10, 20, 30 and 40 interactions each engine recommends 20 pieces it has not shown.

**Share of the 20 recommendations the person really likes** (guided flow, combined models):

| Engine | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| Rocchio | 0.57 | 0.55 | 0.54 | 0.54 | 0.52 |
| Bayesian linear | 0.44 | 0.42 | 0.45 | 0.49 | 0.54 |
| **Hybrid** | 0.56 | 0.62 | 0.65 | 0.68 | **0.69** |

**Other measures at 40 interactions:**

| Engine | Ranking accuracy (AUC) over unseen pieces | Both tastes present (two-taste people) | Variety among the 20 |
|---|---|---|---|
| Rocchio | 0.72 | 46% | 0.38 |
| Bayesian linear | 0.75 | 50% | 0.46 |
| **Hybrid** | **0.83** | **75%** | 0.51 |

**Which image model** (hybrid engine, share liked at 40, by how the person's taste was defined):

| Engines work in | CLIP-defined taste | DINOv2-defined taste | Kind-and-period taste |
|---|---|---|---|
| CLIP only | 0.74 | 0.62 | 0.36 |
| DINOv2 only | 0.59 | 0.76 | 0.46 |
| **Both** | 0.76 | 0.85 | **0.48** |

**Which kind of question** (hybrid engine, share liked):

| Flow | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| Grid only | 0.58 | 0.73 | 0.71 | 0.62 |
| Pairs only | 0.31 | 0.38 | 0.54 | 0.71 |
| One by one only | 0.19 | 0.26 | 0.38 | 0.48 |
| **Guided** | 0.56 | 0.62 | 0.65 | 0.69 |

**Speed** on a 2020 Intel laptop CPU: choosing what to show takes 2–7 ms and making 20 recommendations 11–21 ms,
for every engine. The whole catalogue is scored by brute force; at 3,590 pieces an index would be slower.

### What the experiments say

- Rocchio is the best engine for the first five answers and never improves. One vector is learned fast and is then
  the ceiling.
- The hybrid keeps improving, and it is the only one that reliably keeps two tastes. That gap (75% against about
  half) is the reason it is the default.
- Neither image model wins alone, and each is poor at the other's idea of similarity. Side by side they are best
  on the people neither model defined, which is the fairest test here.
- Grids teach the most per interaction early, because nine pieces are judged at once, but a grid-only visit uses
  up the good pieces and tires the person. Pairs start slowly and finish strongly. The guided order is a compromise
  that is never the worst.

### What surprised me

- **Centring mattered more than the choice of model.** Before the average image was subtracted, nearest neighbours
  were dominated by photographic style: backdrop colour, black-and-white or not.
- **A 10% symmetric error rate destroyed everything.** When only 7% of pieces are liked, one wrong yes in ten
  answers means most likes are mistakes. Real people err asymmetrically, and the simulation now does too. It also
  led to the rule that a single like on its own is not yet a taste.
- **The bandit without forced coverage missed second tastes** in most runs: it found one taste and exploited it. Showing
  every cluster once, and reserving one of each pair for the least-known region, took "both tastes found" from
  about half to three quarters.
- **Thompson sampling on a linear model was the weakest**, against expectation. With 64 dimensions and 40 answers the
  posterior is still wide, so its "plausible tastes" are mostly noise.

## What I rejected, and why

- **Style categories or a tag vocabulary.** The words on the profile page show why they are a poor foundation: they
  are roughly right, never precise.
- **A vector database.** 3,590 × 128 floats is 2 MB; a matrix product scores every piece in under a millisecond.
  pgvector becomes the right answer in the hundreds of thousands, and the engines only need `scores()` to be replaced
  by a nearest-neighbour query to use it.
- **Gaussian-process preference learning.** The kernel model here is a cheap relative of it. A full GP gives better
  uncertainty and costs a matrix inversion per answer; worth trying next, not first.
- **Determinantal point processes for variety.** Maximal marginal relevance does the same job in ten lines and is
  easy to explain to a designer as one slider.
- **Fine-tuning an embedding.** No interaction data exists yet. It is the highest-value next step once it does.
- **UMAP for the map.** t-SNE from scikit-learn was enough for a picture nobody computes on.

## Limits, said plainly

- **The people are simulated.** The numbers compare engines under stated assumptions; they do not show that real
  designers' tastes are learned. That needs real sessions, and the demo logs every answer to `data/events.jsonl`
  (what was shown, what was chosen, how long it took) so that it can be measured.
- **The catalogue is museum pieces**, mostly before 1900, photographed on plain backdrops. A commercial catalogue is
  contemporary and photographed many ways; background removal or cropping to the object would matter more there.
- **Settings were tuned on simulated people** (a different set from those in the tables: `experiments/tune.py`).
- **Museum records are loosely typed.** A title filter removes table knives, panels and bed jackets; some oddities
  remain.
- **Sessions live in memory.** Restarting the API ends every visit.

## With more time

1. Real sessions with a holdout: hide a fifth of each person's likes and measure whether they are recommended.
2. Learn the embedding from interactions (a small projection on top of the frozen models, trained on pairs).
3. Choose pairs by expected information gain instead of the "one known, one unknown" rule.
4. Use response time: a fast yes is a stronger yes. It is logged and unused.
5. Crop to the object before embedding, and embed several views of a piece.
6. Carry a taste into search: the kernel score is already a re-ranker for any filtered result set
   (`/recommendations?kind=seating` does this for kind).

## Layout

```
pipeline/     fetch_catalog.py, fetch_si.py   museum records and images
              build_catalog.py                merge, filter, thumbnails
              embed.py                        CLIP and DINOv2 through onnxruntime; incremental
              layout.py                       the 2D map
engine/       space.py                        centring, PCA, k-means; the catalogue as vectors
              engines.py                      Rocchio, LinTS, Modes (the hybrid)
              session.py                      one visit; what each answer is worth; the profile
api/main.py   FastAPI: sessions, next, answers, changes, profile, recommendations
experiments/  simulate.py, tune.py, smoke.py, results.txt
web/          Next.js 16, React 19, TypeScript, Tailwind 4
```

## Rebuilding the catalogue

```sh
pip install -r requirements-pipeline.txt
# models/: clip_vision.onnx, clip_text.onnx, clip_tokenizer.json (Xenova/clip-vit-base-patch16)
#          dinov2.onnx (Xenova/dinov2-base), from Hugging Face
python pipeline/fetch_catalog.py     # the Met (slow: its API allows about one record a second) and Cleveland
python pipeline/fetch_si.py          # Cooper Hewitt
python pipeline/build_catalog.py && python pipeline/embed.py && python pipeline/layout.py
```

## Deploying

The API image needs no ML runtime, because nothing is embedded at request time: `docker build -t taste-api .` gives
an image of the engine, the catalogue and the thumbnails. Run it on any small container host, then deploy `web/` to
Vercel with `API_URL` set to the API's address.

## Sources

Images and records are from the open-access programmes of The Metropolitan Museum of Art, The Cleveland Museum of
Art, and Cooper Hewitt, Smithsonian Design Museum (Smithsonian Open Access). All are CC0. Each picture in the demo
links to the museum's own record.

## Licence

The code is under the [MIT licence](LICENSE). The museum images and records are CC0, as above.
