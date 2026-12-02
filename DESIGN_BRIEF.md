# Bonga UI — design handoff

**The file to hand over: `bonga/web/static/index.html`.** One self-contained
file, about 900 lines, with its CSS and JavaScript inline. Nothing else is
needed to restyle it, and nothing else should be edited.

It is presented **live over Zoom**, so it is watched by people who have
never seen it, on a shared screen, for about five minutes.

---

## What it does

A local server listens to a microphone (or replays a recorded clip),
transcribes speech that may switch language mid-sentence, and shows it in
one language the listener chose. Three things happen on screen at once:

1. **Live captions** at the bottom, while someone is still speaking. Words
   that two decodes agree on are *settled* and drawn solid; the unsettled
   tail is faded and still changing.
2. **The conversation** in the middle: the translation in large type, the
   original underneath, and the language spans of the last turn.
3. **Controls** at the bottom: start/stop, a clip picker, a file opener.

---

## Free to change

Colour, type, spacing, iconography, the shape and arrangement of panels,
the empty state, the settings drawer's layout, motion.

The current palette is a warm off-white with a green accent and a red stop
button. Dark mode is implemented and must keep working.

---

## Must not change

These are load-bearing. Breaking one breaks the app silently.

- **Element IDs.** The JavaScript addresses everything by `id`. Keep every
  `id` exactly as it is: `dot statusText outputLang settingsBtn empty flow
  outFlow spokenBlock spokenFlow heardBlock heardFlow notes live liveText
  liveRate player playerName audio toggle warm clip clipFilter playClip
  clipFile orclip hint drawer scrim preset budget expect model routing
  hotwords beam batch patience silence sensitivity partials partialEvery
  partialModel captionStyle showSpoken mt closeDrawer`.
- **The `<script>` block.** Restyle the markup and CSS; leave the logic.
- **`[hidden]{display:none !important}`.** Several elements are shown and
  hidden by the `hidden` attribute, and an author `display` value beats the
  browser's rule for it. This line is why the live caption strip is not
  permanently on screen; it caused that bug once already.
- **`.unsettled`** must stay visually weaker than settled caption text.
  That contrast *is* the feature — it shows which words have stopped
  changing.
- **No external requests.** No web fonts, no CDNs. The machine running
  this may have no network, and a demo that waits on a font is a demo that
  fails in front of an audience.
- **No `localStorage` for anything but the caption-style preference.**

---

## Worth designing for

- **The waiting states carry the product.** "Get ready" counts seconds
  while 3GB of models load; the status dot pulses while hearing speech.
  Thirty silent seconds reads as a crash. Make waiting legible.
- **The span display is the research contribution.** A code-switched turn
  shows `[ES] Buenos días, necesito ir al hospital` `[EN KEPT] but I have
  no insurance`. If one thing should look considered, it is this.
- **Phone width matters** — the server can be reached from a phone on the
  same wifi, and the footer already wraps at 560px.
- The settings drawer is deliberately wordy: each control explains the
  trade it makes. Keep the explanations; they can look better.

---

## How to check it still works

```
python scripts\selftest_web.py     # 37 checks, no models, no microphone
python scripts\serve.py            # then open http://127.0.0.1:8000
```

Then: press **Get ready**, wait for "Ready", pick a clip, press **Play it**.
Captions should appear and settle, the audio should play in time with them,
and a mixed clip should show its language spans.
