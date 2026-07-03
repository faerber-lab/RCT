# RCT Dataset — Project Page

A single-file project website for **RCT: A Robot-Collected Touch–Vision–Language Dataset for Tactile Generalization**, in the style of the TVL / NeRF / Nerfies project pages.

Everything lives in `index.html` (HTML + CSS + vanilla JS, no build step). Figures load from `static/images/`; if an image is missing, the page shows a labeled placeholder instead of a broken icon, so the site works before you export any figures. The paper figures are served as optimized **WebP** (`teaser.webp` etc.); the source `*.png/.JPG` exports are kept alongside but are no longer referenced (e.g. `teaser.png` is ~13 MB — safe to delete).

```
rct-website/
├── index.html
└── static/
    ├── images/
    │   ├── teaser.webp           ← Figure 1 (overview, 2000w)
    │   ├── contact_sequence.webp ← Figure 2 (press + force curve)
    │   ├── setup.webp            ← Figure 4 (robot photo)
    │   └── og-card.jpg           ← social-share card (1200×630, from the teaser)
    └── data/
        └── material_0701420/                 ← real example that powers the live demo
            ├── vision/material_image.webp     (photo of the material)
            ├── frame/sensor_{1..3}.webp       (per-sensor no-contact REST frame)
            └── tactile_data/
                └── position_{1..6}/sensor_{1..3}/frame_{00..NN}.webp
```

## Live demo data (real, not synthetic)

The "Interactive · one real robot press" widget in the Findings section is driven by
real dataset files for **`material_0701420`** — a perforated grid panel. Two
segmented selectors switch the live press across **all 6 contact positions × 3 DIGIT
sensors** (18 real presses). Each press starts at the **no-contact rest frame**
(`frame/sensor_S.webp`, slider index 0) and then scrubs that press's ~16 contact
frames (0.10 mm/step); the vision photo shows the same material, and the
per-frame `|f_z|` readouts come from each press's raw force log
(`force_data/position_P_sensor_S.txt`). The data is real, including sensor noise —
a few position/sensor pairs are not strictly monotonic in force, which is faithful
to the dataset.

Frames were converted from the source PNGs to WebP (q90, ~18 KB each; ~320 KB per
press, ~6 MB for all 18). Only the selected press is preloaded; switching loads the
next press on demand and caches it, so scrubbing is always instant. To change the
material or add another, regenerate the WebP frames under
`static/data/<material>/tactile_data/position_P/sensor_S/frame_NN.webp` and replace
the inline `DATA` object in the `<script>` (it maps `position → sensor → {z[], f[]}`,
shallow→deep).

## Preview locally

```bash
cd rct-website
python3 -m http.server 8000
# open http://localhost:8000
```

(Opening `index.html` directly via `file://` also works.)

## Exporting figures from the paper

From the compiled PDF, e.g. with poppler:

```bash
# page 2 contains Figure 1; crop in any image editor afterwards, or
# better: render the original figure source (TikZ/matplotlib) straight to PNG
pdftoppm -png -r 200 -f 2 -l 2 RCT_final.pdf teaser
```

For crisp results, export the original figure assets at 2x resolution (≥1600 px wide) rather than screenshotting the PDF. PNG for plots/diagrams, JPG for the robot photo.

## Customization checklist

Search `index.html` for `TODO` — there are five:

1. **Authors & affiliations** (hero): placeholder names/links are live in the page — replace them with the real list, same order as the arXiv submission.
2. **arXiv button**: replace `XXXX.XXXXX` in the `href` with the arXiv ID once announced.
3. **Code / Video buttons**: set the `href` and delete `class="is-soon"` (and the `aria-disabled` / `tabindex` attributes) once links exist.
4. **Figshare link**: currently the review share link; replace with the public DOI when you publish the item.
5. **BibTeX** in the Citation section: arXiv ID (two spots), author list, and the citation key. Switch to the CoRL/PMLR `@inproceedings` entry on acceptance.

## Deploy to GitHub Pages

**Option A — organization site (recommended, like tactile-vlm.github.io):**

1. Create a new GitHub **organization** named after the project, e.g. `rct-dataset`. An org keeps your personal username out of the URL.
2. In that org, create a repository named exactly `rct-dataset.github.io`.
3. Push the contents of this folder to the repo's default branch (`index.html` at the repo root).
4. The site goes live at `https://rct-dataset.github.io/` within a minute or two.

```bash
cd rct-website
git init && git add -A && git commit -m "RCT project page"
git branch -M main
git remote add origin git@github.com:rct-dataset/rct-dataset.github.io.git
git push -u origin main
```

**Option B — project repo:**

Push to any repo (e.g. `yourname/rct`), then *Settings → Pages → Source: Deploy from a branch → main / root*. The site appears at `https://yourname.github.io/rct/`.

## Going public alongside the arXiv preprint

CoRL 2026's submission policy explicitly permits papers that have previously appeared as a technical report on arXiv, so a public preprint + project page is compatible with the review. Two rules of thumb while the paper is under review:

- The **OpenReview submission stays anonymized** — don't update it with author names, the arXiv link, or this page's URL. If you ever need to cite the preprint inside the paper, refer to it in the third person.
- Keep the anonymized Figshare share link alive until the decision, so the link inside the submitted PDF keeps working for reviewers, even after you publish the dataset with a real DOI.
