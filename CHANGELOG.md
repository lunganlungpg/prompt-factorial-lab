# Changelog

## Unreleased

- The live page is easier to read and to use: darker links. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: after a failed call all remaining calls were still sent and paid, and their answers were thrown away. Now nothing new is sent and every answer that arrives is stored.
- A last line of the store that was cut off by a crash no longer blocks the next run.

- Fixed: with the same store, a second model got the answers of the first one. Answers are now kept separately for every model and address. Answers that were stored for a service before this version are asked again.
- Items in a CSV file saved by a spreadsheet are read correctly.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
