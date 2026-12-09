# Phorm Language Reference

This directory contains the complete LaTeX source for the Phorm Language Reference manual.

## Files

- `phorm-reference.tex` - Main document file
- `ch01-introduction.tex` - Chapter 1: Introduction
- `ch02-lexical-structure.tex` - Chapter 2: Lexical Structure
- `ch03-types.tex` - Chapter 3: Types and Type System
- `ch04-expressions.tex` - Chapter 4: Expressions
- `ch05-statements.tex` - Chapter 5: Statements
- `ch06-functions.tex` - Chapter 6: Functions and Lambdas
- `ch07-memory.tex` - Chapter 7: Memory Management
- `ch08-control-flow.tex` - Chapter 8: Control Flow
- `ch09-advanced-features.tex` - Chapter 9: Advanced Features
- `ch10-standard-library.tex` - Chapter 10: Standard Library
- `ch11-compile-time.tex` - Chapter 11: Compile-Time Evaluation
- `ch12-macros.tex` - Chapter 12: Macros
- `ch13-aot.tex` - Chapter 13: Ahead-of-Time Compilation
- `appendix-grammar.tex` - Appendix A: Formal Grammar
- `appendix-operators.tex` - Appendix B: Operator Reference
- `appendix-keywords.tex` - Appendix C: Keyword Reference

## Compiling the Document

### Requirements

- LaTeX distribution (TeX Live, MiKTeX, or MacTeX)
- Required packages (usually included in full LaTeX distributions):
  - lmodern
  - geometry
  - fancyhdr
  - listings
  - xcolor
  - hyperref
  - titlesec
  - tocloft
  - amsmath, amssymb
  - graphicx
  - booktabs
  - longtable
  - enumitem

### Compilation Commands

Using pdflatex (recommended):

```bash
cd reference
pdflatex phorm-reference.tex
pdflatex phorm-reference.tex  # Run twice for TOC and references
```

Using latexmk (automatic compilation):

```bash
cd reference
latexmk -pdf phorm-reference.tex
```

### Output

The compilation produces `phorm-reference.pdf` containing the complete language reference.

## Document Structure

The reference is organized as a professional textbook with:

- Title page
- Copyright page
- Table of contents
- Preface
- 10 chapters covering all language features
- 3 appendices with formal specifications
- Syntax highlighting for code examples
- Cross-references and hyperlinks

## Customization

### Changing Page Size

Edit the `\geometry` section in `phorm-reference.tex`:

```latex
\geometry{
    letterpaper,  % or a4paper
    left=1.25in,
    right=1.25in,
    top=1in,
    bottom=1in
}
```

### Modifying Code Style

The Phorm language definition and listings style can be customized in the
`\lstdefinelanguage` and `\lstset` sections of `phorm-reference.tex`.

## Contributing

When adding new language features, update the relevant chapter(s) and appendices:

1. Add syntax to formal grammar (Appendix A)
2. Add operators to operator reference (Appendix B) if applicable
3. Add keywords to keyword reference (Appendix C) if applicable
4. Update relevant chapters with examples and explanations
5. Recompile the document to verify formatting

## License

Copyright (c) Marc Paschover. Licensed under the MIT License with an exception for
compiled programs, as Phorm is (`../LICENSE`).
