# Fonts for generated PDFs (DFX-116)

ReportLab's built-in fonts (Helvetica, Courier) cover Latin-1 only, so ₹ and
Indian-language text came out as black boxes. `file_gen_backend` registers
these fonts instead and picks one per run of text:

| Family | Files | Covers |
|---|---|---|
| Noto Sans | `NotoSans-{Regular,Bold,Italic,BoldItalic}.ttf` | Latin, Greek, Cyrillic, ₹ € £ and other symbols |
| Noto Sans Mono | `NotoSansMono-{Regular,Bold}.ttf` | code |
| Noto Sans *Script* | `NotoSans{Devanagari,Bengali,Gurmukhi,Gujarati,Oriya,Tamil,Telugu,Kannada,Malayalam}-{Regular,Bold}.ttf` | Hindi, Marathi, Nepali, Bengali, Assamese, Punjabi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam |

Indian scripts are shaped with HarfBuzz (`uharfbuzz`), so vowel signs and
conjuncts are placed correctly.

Source: https://github.com/notofonts/notofonts.github.io, downloaded
2026-12-23. Noto Sans and Noto Sans Mono are the `hinted/ttf/` builds; the
Indian-script fonts are the `full/ttf/` builds, which also contain Latin
digits and punctuation (the hinted Bengali and Gujarati builds have none).
ReportLab shapes each word with one font, so "বাংলা:" needs the colon in
the Bengali font.
Licence: SIL Open Font License 1.1, see `OFL.txt`. The fonts may be bundled
and redistributed with this app; they may not be sold on their own.

CJK, Arabic and other scripts are not bundled yet (Noto Sans CJK alone is
over 15 MB); text in them still shows as boxes.
