# Dashboard design note

The reference is a maintenance control room, not a data-science notebook. The
person using this screen is deciding which engines come off wing next month.
That has three consequences for the design, and they drive everything below.

## Palette

Light instrument face. A dark ground with six saturated series colours is the
default look for ML dashboards and it is the wrong one here: on that ground a
red status line stops reading as a status line, because everything is already
shouting.

| token | hex | used for |
|:---|:---|:---|
| `paper` | `#F3F2EE` | display background |
| `panel` | `#FFFFFF` | instrument face, cards, table ground |
| `ink` | `#1B1F23` | primary text, tick marks on a prediction |
| `muted` | `#6E7276` | labels, annotations, the calibrated diagonal |
| `grid` | `#D8D5CD` | hairline rules and gridlines |
| `trace` | `#23566B` | the primary data trace and serviceable status |
| `trace_alt` | `#7A6A52` | comparison series, ground truth markers |
| `band` | `#B7C7CE` | prediction interval fill |
| `ok` | `#37624A` | serviceable, within limits |
| `caution` | `#B07D2B` | advisory, approaching a limit |
| `alarm` | `#B3261E` | **one meaning only:** the policy says remove this engine |

`alarm` appears on exactly two things: an engine at or past its removal limit,
and the limit rule itself. It is never used for emphasis, for a series colour,
or for a negative number. That is the whole reason it still works when it
appears.

## Type

Monospace throughout — `ui-monospace, DejaVu Sans Mono, SF Mono, Menlo,
Consolas`. Cycle counts, RUL estimates and interval bounds are read as columns
of figures, and a proportional font makes them ragged. Headings are uppercase
with wide tracking, which is the vocabulary of an exceedance page rather than a
report. Body copy is deliberately small and dense: the fleet table wants forty
rows visible, not eight.

## Wireframe

```
┌ sidebar ────────┐┌ FLEET — FD004 ─────────────────────────────────────────┐
│ TIME-ON-WING    ││ ┌ status strip ────────────────────────────────────┐   │
│ run directory   ││ │ FLEET 248 ESN │ SUBSET FD004 │ LIMIT 27 │ AT 31  │   │
│ analysis dir    ││ └──────────────────────────────────────────────────┘   │
│                 ││ ESN 042 ▐████████▌      │              ← alarm colour  │
│ subset  [FD004] ││ ESN 007  ▐██████▌  ○    │                              │
│ model   [lgbm-q]││ ESN 118      ▐█████▌ ○  │                              │
│ ratio   20:1    ││ ESN 201          ▐████▌ │ ○                            │
│                 ││ ...                     ╎ REMOVAL LIMIT                │
│ screen          ││  ▌ = 80% interval   │ = estimate   ○ = truth           │
│  ( ) Fleet      ││ ┌ tail-number table, sortable, 40 rows ────────────┐   │
│  ( ) Engine     ││ │ ESN  STATUS  TOW  RUL EST  LO  HI  REMOVAL IN    │   │
│  ( ) Model      ││ └──────────────────────────────────────────────────┘   │
│  ( ) Policy     │└────────────────────────────────────────────────────────┘
└─────────────────┘
```

* **Fleet** — every engine as a row, sorted by predicted RUL, interval drawn as
  a bar, the removal limit as a vertical rule, one alarm colour for engines the
  policy has called. Truth is overlaid as a hollow marker so the screen can be
  read as an evaluation as well as a plan.
* **Engine** — sensor traces with the detected onset marked, the fused health
  index against its 1/0 references, and the RUL estimate as a function of how
  much of the record has arrived, with the interval band around it. That last
  plot is the one most C-MAPSS projects omit and it is the one that shows
  whether the model is actually learning as the engine degrades.
* **Model** — error against true RUL (above zero is a late prediction, the
  dangerous side), the calibration curve, the four-subset benchmark table, and
  the per-subset data-handling facts: conditions recovered, sensors kept, the
  window length actually used and why.
* **Policy** — the cost-ratio slider driving the removal limit, the resulting
  expected cost per engine, and the comparison against run-to-failure and
  hard-time replacement.

## Vocabulary

Engines are ESNs, not "samples". Age is *time on wing*. A prediction is an
*estimate*; the interval is a *band*; crossing it is an *exceedance*. The status
words are `SERVICEABLE` and `REMOVE`. None of this is decoration — it is the
language of the person the screen is for, and using it correctly is a large part
of why a domain reviewer would trust the rest.
