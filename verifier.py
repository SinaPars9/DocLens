import ast
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple


@dataclass(frozen=True)
class NumberToken:
    value: float
    raw: str
    unit: str  # "percent" | "point" | "amount" | "plain"
    decimals: int
    start: int = 0
    end: int = 0


@dataclass(frozen=True)
class EvidenceUnit:
    """One sentence or table row of source text, with its parsed numbers."""

    text: str  # display text (table header + row when available)
    body: str  # sentence/row only, used for number extraction and keywords
    chunk_index: int
    kind: str  # "sentence" | "table_row"
    header: Optional[str]
    tokens: Tuple[NumberToken, ...]


@dataclass(frozen=True)
class Derivation:
    label: str
    value: float
    operand_values: Tuple[float, ...]
    evidence_indices: Tuple[int, ...] = ()


class AnswerVerifier:
    # Page/table/section references are citations, not numeric claims.
    _REFERENCE_PATTERN = re.compile(
        r"(?i)\b(?:pages?|pp?\.?|tables?|figures?|figs?\.?|sections?|secs?\.?|"
        r"chapters?|appendices|appendix|exhibits?)\s*"
        r"\d+(?:\s*(?:,|&|and|to|through|[–\-])\s*\d+)*"
    )
    _POINT_SUFFIX = re.compile(
        r"(?i)^\s*(?:percentage\s+points?|pct\.?\s*points?|pp|pts?|points?)\b"
    )
    _SECTION_PREFIX = re.compile(r"(?m)^\s*\d{1,2}\.\s+(?=[A-Z])")

    def __init__(self) -> None:
        self.number_pattern: re.Pattern[str] = re.compile(
            r"(?<!\w)(?:[-+]?[£$€]?\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:%|[KMBkmb])?(?!\w)"
            r"|\(\s?[£$€]?\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s?\)(?!\w))"
        )

        self.math_words_pattern: re.Pattern[str] = re.compile(
            r"\b("
            r"difference|sum|total|totaled|average|mean|median|combined|count|amount|"
            r"multiply|multiplied|times|divide|divided|division|quotient|plus|minus|product|calculated|computed|derived|"
            r"rate|ratio|margin|percentage|percent|proportion|fraction|"
            r"compare[ds]?|comparison|roughly|approximately|approx"
            r")\b|(?<=\d)\s*[\+\-\*\/\÷\=\×]\s*(?=\d)",
            re.IGNORECASE,
        )
        # An operation must be stated for a value to be called "derived":
        # symbolic arithmetic, or a word like "plus"/"divided by".
        self.operation_pattern: re.Pattern[str] = re.compile(
            r"(?i)\b(?:sum|difference|product|ratio|average|mean|divided|"
            r"multiplied|plus|minus|times)\b"
            r"|(?<=\d)\s*[+\-*/÷×=]\s*(?=\d)"
        )
        self.increase_pattern: re.Pattern[str] = re.compile(
            r"\b(increase[ds]?|rise|risen|rose|grew|growth|grow|up|higher|gain(?:ed)?|surge[ds]?|climb(?:s|ed|ing)?)\b",
            re.IGNORECASE,
        )
        # "calculated"/"computed"/"derived" mark a value as arithmetic output
        # even when no symbol or operation word (+ - / divided) is present.
        self.calc_cue_pattern: re.Pattern[str] = re.compile(
            r"(?i)\b(?:calculated|computed|derived|converted)\b"
        )
        self.decrease_pattern: re.Pattern[str] = re.compile(
            r"\b(decrease[ds]?|drop(?:ped)?|fall|fell|decline[ds]?|down|lower|loss|slump(?:ed)?)\b",
            re.IGNORECASE,
        )

        # Symbolic equations, e.g. "2,400,000 + 1,416,000 = 3,816,000".
        # Runs on text normalized by _normalize_equation_text().
        self.equation_pattern: re.Pattern[str] = re.compile(
            r"((?:-?\d+(?:\.\d+)?)(?:\s*[+\-*/]\s*-?\d+(?:\.\d+)?)+)\s*=\s*(-?\d+(?:\.\d+)?)"
        )

        # Word-form equations, e.g. "the difference between A and B is C".
        self.word_equation_pattern: re.Pattern[str] = re.compile(
            r"\b(sum|difference|product|ratio|average|mean)\s+(?:of|between)\s+"
            r"(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        )

    # ------------------------------------------------------------------
    # Number handling
    # ------------------------------------------------------------------

    def _normalize_number(self, raw: str) -> Optional[float]:
        clean = (
            raw.replace(",", "")
            .replace("£", "")
            .replace("$", "")
            .replace("€", "")
            .strip()
        )
        is_negative = False

        if clean.startswith("(") and clean.endswith(")"):
            is_negative = True
            clean = clean[1:-1].strip()

        multiplier = 1.0
        if clean.endswith("K") or clean.endswith("k"):
            multiplier = 1000.0
            clean = clean[:-1]
        elif clean.endswith("M") or clean.endswith("m"):
            multiplier = 1000000.0
            clean = clean[:-1]
        elif clean.endswith("B") or clean.endswith("b"):
            multiplier = 1000000000.0
            clean = clean[:-1]
        elif clean.endswith("%"):
            clean = clean[:-1]

        try:
            val = float(clean) * multiplier
            return -val if is_negative else val
        except ValueError:
            return None

    _YEAR_CONTEXT_BEFORE = re.compile(
        r"(?i)\b(?:in|for|since|by|during|throughout|fiscal|year|fy|cy|ended|of|as\s+of)\s*$"
    )
    _YEAR_CONTEXT_AFTER = re.compile(
        r"(?i)^\s*(?:fiscal\s+year|fy|year|annual|report|results?)\b"
    )

    def _is_year_context(self, text: str, start: int, end: int) -> bool:
        before = text[max(0, start - 16) : start]
        after = text[end : end + 14]
        return bool(
            self._YEAR_CONTEXT_BEFORE.search(before)
            or self._YEAR_CONTEXT_AFTER.search(after)
        )

    _SCALE_WORDS = {
        "thousand": 1e3,
        "million": 1e6,
        "mn": 1e6,
        "billion": 1e9,
        "bn": 1e9,
    }

    def _normalize_scale_words(self, text: str) -> str:
        """Turn "2.4 million" into a plain number so it can be compared."""

        def repl(match: re.Match[str]) -> str:
            value = float(match.group(1).replace(",", ""))
            scaled = value * self._SCALE_WORDS[match.group(2).lower()]
            if scaled == int(scaled):
                return f"{scaled:,.0f}"
            return f"{scaled:.6f}".rstrip("0").rstrip(".")

        return re.sub(
            r"(?i)\b(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|mn|bn)\b",
            repl,
            text,
        )

    @staticmethod
    def _decimals_from_raw(raw: str) -> int:
        text = raw.strip()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1]
        text = text.replace(",", "").strip().lstrip("+-£$€ ").rstrip("%KMBkmb ")
        if "." in text:
            return len(text.split(".", 1)[1])
        return 0

    def _token_unit(self, raw: str, text: str, end: int) -> str:
        stripped = raw.strip()
        if stripped.endswith("%"):
            return "percent"
        if self._POINT_SUFFIX.match(text[end : end + 24]):
            return "point"
        if (
            "£" in stripped
            or "$" in stripped
            or "€" in stripped
            or "," in stripped
            or stripped[-1:] in "KMBkmb"
        ):
            return "amount"
        return "plain"

    def _extract_tokens(self, text: str) -> List[NumberToken]:
        normalized = self._normalize_scale_words(text)
        cleaned = self._REFERENCE_PATTERN.sub(
            lambda m: " " * len(m.group()), normalized
        )
        cleaned = self._SECTION_PREFIX.sub(lambda m: " " * len(m.group()), cleaned)
        tokens: List[NumberToken] = []
        for m in self.number_pattern.finditer(cleaned):
            val = self._normalize_number(m.group())
            if val is None:
                continue
            # A plain 4-digit integer in a year phrase is a date, not a quantity.
            # Outside year context it is a real number ("1,950 units in 2025").
            if 1900 <= val <= 2099 and val == int(val):
                if self._is_year_context(cleaned, m.start(), m.end()):
                    continue
            tokens.append(
                NumberToken(
                    value=val,
                    raw=m.group(),
                    unit=self._token_unit(m.group(), cleaned, m.end()),
                    decimals=self._decimals_from_raw(m.group()),
                    start=m.start(),
                    end=m.end(),
                )
            )
        return tokens

    def _extract_numbers(self, text: str) -> List[float]:
        return [token.value for token in self._extract_tokens(text)]

    # ------------------------------------------------------------------
    # Chunk text
    # ------------------------------------------------------------------

    # A chunk's page_content is "Context: <LLM-generated summary>\n\nChunk: <body>"
    # (or "Table Data:" for tables). The LLM summary is not document evidence, so
    # it must never be counted as source numbers or quoted as a source snippet.
    _CONTEXT_PREFIX = re.compile(
        r"\A\s*Context:.*?\n\s*\n(?:Chunk: |Table Data:\n)", re.DOTALL
    )

    def _chunk_text(self, chunk: Dict[str, Any]) -> str:
        text = str(chunk.get("text", ""))
        stripped = self._CONTEXT_PREFIX.sub("", text, count=1)
        if stripped.strip():
            return stripped
        metadata = chunk.get("metadata") or {}
        return str(metadata.get("raw_text") or "")

    @staticmethod
    def _half_unit(value: float) -> float:
        """Half a unit in the last printed digit of a value (14.3 -> 0.05)."""
        text = f"{value:.12f}".rstrip("0")
        decimals = len(text.split(".")[1]) if "." in text else 0
        return 0.5 * (10 ** -decimals)

    @classmethod
    def _close(cls, candidate: float, claimed: float) -> bool:
        """Compare against the claimed value's printed precision, not both values'.

        Using the coarser of the two values let a decimal claim match an
        integer candidate 0.5 away (31.4 accepted 31; 13.5 accepted 14).
        """
        return abs(candidate - claimed) <= max(1e-9, cls._half_unit(claimed))

    @staticmethod
    def _format_number(value: float) -> str:
        if value == int(value):
            return f"{value:,.0f}"
        return f"{value:,.2f}"

    # ------------------------------------------------------------------
    # Arithmetic verification
    # ------------------------------------------------------------------

    def _normalize_equation_text(self, text: str) -> str:
        text = (
            text.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
        )
        text = re.sub(r"(?i)\bmultiplied\s+by\b", "*", text)
        text = re.sub(r"(?i)\bdivided\s+by\b", "/", text)
        text = re.sub(r"(?i)\bplus\b", "+", text)
        text = re.sub(r"(?i)\bminus\b", "-", text)
        text = re.sub(r"(?i)\btimes\b", "*", text)
        text = re.sub(
            r"(?i)\b(?:equals?|equal\s+to|is\s+equal\s+to|results?\s+in|gives?|yields?)\b",
            "=",
            text,
        )
        # "the difference between A and B is C" -> "... = C"
        text = re.sub(r"(?i)\b(?:is|was|were|becomes?)\b", "=", text)
        text = re.sub(r"[£$€]", "", text)
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        # Accounting-style "(1,234)" is treated as a plain positive number here;
        # _extract_numbers() keeps the negative-sign interpretation for claims.
        text = re.sub(r"(?<!\w)\((\d[\d,]*(?:\.\d+)?)\)", r"\1", text)
        return text

    def _eval_node(self, node: ast.AST) -> float:
        """Evaluate a whitelisted arithmetic AST without using eval()."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return operand
            raise ValueError("unsupported unary operator")

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError
                return left / right
            raise ValueError("unsupported binary operator")

        raise ValueError("unsupported expression")

    def _eval_expression(self, expression: str) -> Optional[float]:
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            return None

        try:
            return self._eval_node(tree.body)
        except (ValueError, ZeroDivisionError):
            return None

    def _word_candidates(self, kind: str, a: float, b: float) -> List[float]:
        kind = kind.lower()
        if kind == "sum":
            return [a + b]
        if kind == "difference":
            return [a - b, b - a]
        if kind == "product":
            return [a * b]
        if kind == "ratio":
            return [a / b] if b else []
        if kind in ("average", "mean"):
            return [(a + b) / 2]
        return []

    def _extract_equations(
        self, sentence: str
    ) -> List[Tuple[str, List[float], float, bool]]:
        """Return (expression, computed candidates, claimed result, is_percent)."""
        text = self._normalize_equation_text(sentence)
        equations: List[Tuple[str, List[float], float, bool]] = []

        for match in self.equation_pattern.finditer(text):
            expression = match.group(1).strip()
            claimed = float(match.group(2))
            is_percent = text[match.end() : match.end() + 1] == "%"
            value = self._eval_expression(expression)
            if value is not None:
                candidates = [value, value * 100.0] if is_percent else [value]
                equations.append((expression, candidates, claimed, is_percent))

        for match in self.word_equation_pattern.finditer(text):
            kind = match.group(1).lower()
            a = float(match.group(2))
            b = float(match.group(3))
            claimed = float(match.group(4))
            candidates = self._word_candidates(kind, a, b)
            if candidates:
                label = (
                    f"{kind} of {self._format_number(a)} and "
                    f"{self._format_number(b)}"
                )
                equations.append((label, candidates, claimed, False))

        return equations

    def _verify_equations(
        self, equations: List[Tuple[str, List[float], float, bool]]
    ) -> Tuple[str, str]:
        checked: List[str] = []

        for expression, candidates, claimed, is_percent in equations:
            if not any(self._close(candidate, claimed) for candidate in candidates):
                computed = candidates[-1] if is_percent else candidates[0]
                suffix = "%" if is_percent else ""
                return (
                    "⚠️ Contradicted",
                    f"Arithmetic check failed: {expression} = {computed:,.2f}{suffix}, "
                    f"but the answer states {claimed:,.2f}{suffix}.",
                )
            suffix = "%" if is_percent else ""
            checked.append(f"{expression} = {claimed:,.2f}{suffix}")

        return (
            "✅ Calculated (Verified)",
            "Arithmetic checked: " + "; ".join(checked) + ".",
        )

    @staticmethod
    def _units_compatible(claimed_unit: str, source_unit: str) -> bool:
        if claimed_unit == "percent":
            return source_unit == "percent"
        if claimed_unit == "point":
            return source_unit == "point"
        return source_unit in ("amount", "plain")

    def _token_matches(self, claimed: NumberToken, source: NumberToken) -> bool:
        if not self._units_compatible(claimed.unit, source.unit):
            return False
        tolerance = max(1e-9, 0.5 * 10 ** -claimed.decimals)
        return abs(source.value - claimed.value) <= tolerance

    @staticmethod
    def _value_matches_token(value: float, token: NumberToken) -> bool:
        tolerance = max(1e-9, 0.5 * 10 ** -token.decimals)
        return abs(value - token.value) <= tolerance

    def _source_numbers(self, chunks: List[Dict[str, Any]]) -> List[float]:
        numbers: List[float] = []
        for chunk in chunks:
            numbers.extend(self._extract_numbers(self._chunk_text(chunk)))
        return numbers

    def _evidence_units(self, chunks: List[Dict[str, Any]]) -> List[EvidenceUnit]:
        """Split source chunks into sentences and table rows with parsed numbers."""
        units: List[EvidenceUnit] = []
        for chunk_index, chunk in enumerate(chunks):
            text = self._chunk_text(chunk)
            header: Optional[str] = None
            seen_table_row = False
            prose: List[str] = []

            def flush_prose() -> None:
                if not prose:
                    return
                joined = " ".join(
                    part.strip() for part in prose if part.strip()
                )
                prose.clear()
                if not joined:
                    return
                for sentence in re.split(r"(?<=[.!?])\s+", joined):
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    tokens = tuple(self._extract_tokens(sentence))
                    if tokens:
                        units.append(
                            EvidenceUnit(
                                sentence,
                                sentence,
                                chunk_index,
                                "sentence",
                                None,
                                tokens,
                            )
                        )

            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("|"):
                    flush_prose()
                    if self._SEPARATOR_ROW.match(stripped):
                        continue
                    tokens = tuple(self._extract_tokens(stripped))
                    if not seen_table_row:
                        seen_table_row = True
                        # A first row with no numbers is the markdown header.
                        # A first row with numbers is data (some fixtures have
                        # headerless tables such as "| 2024 | £2,100,000 |").
                        if not tokens:
                            header = stripped
                            continue
                    if tokens:
                        display = f"{header}\n{stripped}" if header else stripped
                        units.append(
                            EvidenceUnit(
                                display,
                                stripped,
                                chunk_index,
                                "table_row",
                                header,
                                tokens,
                            )
                        )
                else:
                    if stripped.lower().startswith("table data:"):
                        continue
                    prose.append(stripped)
            flush_prose()
        return units

    _STOP_WORDS = frozenset(
        {
            "about", "after", "also", "and", "are", "because", "been", "before",
            "being", "between", "both", "but", "could", "did", "does", "each",
            "from", "had", "has", "have", "here", "however", "into", "its",
            "just", "many", "more", "most", "much", "not", "only", "other",
            "over", "same", "should", "some", "such", "than", "that", "the",
            "their", "them", "then", "there", "these", "they", "this", "those",
            "through", "under", "very", "was", "were", "what", "when", "where",
            "which", "while", "with", "would",
        }
    )

    def _keywords(self, text: str) -> set:
        return {
            word
            for word in re.findall(r"[a-z]{4,}", text.lower())
            if word not in self._STOP_WORDS
        }

    def _scoped_indices(
        self, claim_text: str, evidence: List[EvidenceUnit]
    ) -> set:
        """Evidence units sharing the most content words with an anchorless claim."""
        claim_words = self._keywords(claim_text)
        if not claim_words:
            return set()
        scored: List[Tuple[int, int]] = []
        for index, unit in enumerate(evidence):
            if not any(t.unit in ("amount", "plain") for t in unit.tokens):
                continue
            overlap = len(claim_words & self._keywords(unit.body))
            if overlap:
                scored.append((overlap, index))
        if not scored:
            return set()
        best = max(score for score, _ in scored)
        return {index for score, index in scored if score == best}

    # ------------------------------------------------------------------
    # Derivation
    # ------------------------------------------------------------------

    def _amount_items(
        self, evidence: List[EvidenceUnit]
    ) -> List[Tuple[float, int]]:
        items: List[Tuple[float, int]] = []
        seen = set()
        for index, unit in enumerate(evidence):
            for token in unit.tokens:
                if token.unit not in ("amount", "plain") or token.value == 0:
                    continue
                key = (round(token.value, 6), index)
                if key in seen:
                    continue
                seen.add(key)
                items.append((token.value, index))
        return items

    def _percent_items(
        self, evidence: List[EvidenceUnit]
    ) -> List[Tuple[float, int]]:
        items: List[Tuple[float, int]] = []
        seen = set()
        for index, unit in enumerate(evidence):
            for token in unit.tokens:
                if token.unit != "percent":
                    continue
                key = (round(token.value, 6), index)
                if key in seen:
                    continue
                seen.add(key)
                items.append((token.value, index))
        return items

    def _local_amount_pairs(
        self, evidence: List[EvidenceUnit], indices: set
    ) -> List[Tuple[float, int, float, int]]:
        """Amount pairs that occur together in one source sentence or table row."""
        pairs: List[Tuple[float, int, float, int]] = []
        for index in sorted(indices):
            values: List[float] = []
            seen: set = set()
            for token in evidence[index].tokens:
                if token.unit not in ("amount", "plain") or token.value == 0:
                    continue
                key = round(token.value, 6)
                if key in seen:
                    continue
                seen.add(key)
                values.append(token.value)
            for i, a in enumerate(values):
                for b in values[i + 1 :]:
                    if abs(a - b) < 1e-12:
                        continue
                    pairs.append((a, index, b, index))
        return pairs

    def _derive_percent(
        self,
        token: NumberToken,
        claim_text: str,
        matched_claim_tokens: List[NumberToken],
        evidence: List[EvidenceUnit],
        amounts: List[Tuple[float, int]],
    ) -> Optional[Derivation]:
        anchors = {
            round(t.value, 6)
            for t in matched_claim_tokens
            if t.unit in ("amount", "plain")
        }
        pair_groups: List[List[Tuple[float, int, float, int]]] = []

        if anchors:
            anchor_indices = {
                index
                for value, index in amounts
                if value > 0 and round(value, 6) in anchors
            }
            anchored = self._local_amount_pairs(evidence, anchor_indices)
            if anchored:
                pair_groups.append(anchored)

        scope = self._scoped_indices(claim_text, evidence)
        if scope:
            scoped = self._local_amount_pairs(evidence, scope)
            if scoped:
                pair_groups.append(scoped)

        for pairs in pair_groups:
            for a, ia, b, ib in pairs:
                candidates = [
                    (
                        f"({self._format_number(b)} - {self._format_number(a)}) / "
                        f"{self._format_number(a)} * 100",
                        (b - a) / a * 100.0,
                        (a, b),
                        (ia, ib),
                    ),
                    (
                        f"({self._format_number(a)} - {self._format_number(b)}) / "
                        f"{self._format_number(b)} * 100",
                        (a - b) / b * 100.0,
                        (b, a),
                        (ib, ia),
                    ),
                    (
                        f"{self._format_number(a)} / {self._format_number(b)} * 100",
                        a / b * 100.0,
                        (a, b),
                        (ia, ib),
                    ),
                    (
                        f"{self._format_number(b)} / {self._format_number(a)} * 100",
                        b / a * 100.0,
                        (b, a),
                        (ib, ia),
                    ),
                ]
                for label, value, operands, indices in candidates:
                    if self._value_matches_token(value, token):
                        return Derivation(
                            label,
                            value,
                            operands,
                            tuple(sorted(set(indices))),
                        )
        return None

    def _derive_point(
        self,
        token: NumberToken,
        claim_text: str,
        matched_claim_tokens: List[NumberToken],
        evidence: List[EvidenceUnit],
    ) -> Optional[Derivation]:
        decimals = max(1, token.decimals)
        groups: List[List[Tuple[float, int]]] = []
        matched_percents = [
            t.value for t in matched_claim_tokens if t.unit == "percent"
        ]
        if len(matched_percents) >= 2:
            groups.append([(value, -1) for value in matched_percents])
        else:
            scope = self._scoped_indices(claim_text, evidence)
            if scope:
                groups.append(
                    [
                        (value, index)
                        for value, index in self._percent_items(evidence)
                        if index in scope
                    ]
                )
        for percents in groups:
            for i, (p1, i1) in enumerate(percents):
                for p2, i2 in percents[i + 1 :]:
                    if abs(p1 - p2) < 1e-12:
                        continue
                    for hi, lo, hi_i, lo_i in (
                        (p1, p2, i1, i2),
                        (p2, p1, i2, i1),
                    ):
                        diff = hi - lo
                        if self._value_matches_token(diff, token):
                            indices = tuple(sorted({hi_i, lo_i} - {-1}))
                            return Derivation(
                                f"{hi:.{decimals}f}% - {lo:.{decimals}f}%",
                                diff,
                                (hi, lo),
                                indices,
                            )
        return None

    def _derive_amount(
        self,
        token: NumberToken,
        claim_text: str,
        matched_claim_tokens: List[NumberToken],
        evidence: List[EvidenceUnit],
        amounts: List[Tuple[float, int]],
    ) -> Optional[Derivation]:
        anchors = {
            round(t.value, 6)
            for t in matched_claim_tokens
            if t.unit in ("amount", "plain")
        }
        pair_groups: List[List[Tuple[float, int, float, int]]] = []

        if anchors:
            anchor_indices = {
                index
                for value, index in amounts
                if round(value, 6) in anchors
            }
            anchored = self._local_amount_pairs(evidence, anchor_indices)
            if anchored:
                pair_groups.append(anchored)
        else:
            scope = self._scoped_indices(claim_text, evidence)
            if scope:
                scoped = self._local_amount_pairs(evidence, scope)
                if scoped:
                    pair_groups.append(scoped)

        for pairs in pair_groups:
            for a, ia, b, ib in pairs:
                candidates = [
                    (
                        f"{self._format_number(a)} - {self._format_number(b)}",
                        a - b,
                        (a, b),
                        (ia, ib),
                    ),
                    (
                        f"{self._format_number(b)} - {self._format_number(a)}",
                        b - a,
                        (b, a),
                        (ib, ia),
                    ),
                    (
                        f"{self._format_number(a)} + {self._format_number(b)}",
                        a + b,
                        (a, b),
                        (ia, ib),
                    ),
                    (
                        f"{self._format_number(a)} * {self._format_number(b)}",
                        a * b,
                        (a, b),
                        (ia, ib),
                    ),
                ]
                if b:
                    candidates.append(
                        (
                            f"{self._format_number(a)} / {self._format_number(b)}",
                            a / b,
                            (a, b),
                            (ia, ib),
                        )
                    )
                if a:
                    candidates.append(
                        (
                            f"{self._format_number(b)} / {self._format_number(a)}",
                            b / a,
                            (b, a),
                            (ib, ia),
                        )
                    )
                for label, value, operands, indices in candidates:
                    if self._value_matches_token(value, token):
                        return Derivation(
                            label,
                            value,
                            operands,
                            tuple(sorted(set(indices))),
                        )
        return None

    def _derive_token(
        self,
        token: NumberToken,
        claim_text: str,
        matched_claim_tokens: List[NumberToken],
        evidence: List[EvidenceUnit],
        amounts: List[Tuple[float, int]],
        allow_amount_derivation: bool,
    ) -> Optional[Derivation]:
        if token.unit == "percent":
            return self._derive_percent(
                token, claim_text, matched_claim_tokens, evidence, amounts
            )
        if token.unit == "point":
            return self._derive_point(
                token, claim_text, matched_claim_tokens, evidence
            )
        if allow_amount_derivation:
            return self._derive_amount(
                token, claim_text, matched_claim_tokens, evidence, amounts
            )
        return None

    def _format_derivation(
        self, derivation: Derivation, token: NumberToken
    ) -> str:
        if token.unit == "percent":
            decimals = max(1, token.decimals)
            return f"{derivation.label} = {derivation.value:.{decimals}f}%"
        if token.unit == "point":
            decimals = max(1, token.decimals)
            return f"{derivation.label} = {derivation.value:.{decimals}f} pt"
        return (
            f"{derivation.label} = "
            f"{self._format_number(derivation.value)}"
        )

    def _derive_missing(
        self,
        claim_tokens: List[NumberToken],
        missing: List[NumberToken],
        claim_text: str,
        matched_claim_tokens: List[NumberToken],
        evidence: List[EvidenceUnit],
        amounts: List[Tuple[float, int]],
        allow_amount_derivation: bool,
    ) -> Tuple[List[str], List[NumberToken], set, set]:
        traces: List[str] = []
        remaining: List[NumberToken] = []
        operand_values: set = set()
        evidence_indices: set = set()
        for token in missing:
            derivation = self._derive_token(
                token,
                claim_text,
                matched_claim_tokens,
                evidence,
                amounts,
                allow_amount_derivation,
            )
            if derivation is None:
                remaining.append(token)
                continue
            traces.append(self._format_derivation(derivation, token))
            operand_values.update(derivation.operand_values)
            evidence_indices.update(derivation.evidence_indices)
        return traces, remaining, operand_values, evidence_indices

    # ------------------------------------------------------------------
    # Source matching
    # ------------------------------------------------------------------

    _FROM_TO = re.compile(r"(?i)\bfrom\s+([^;]+?)\s+to\s+([^;]+)")

    def _direction_pair(self, sentence: str) -> Optional[Tuple[float, float]]:
        """Only an explicit "from A to B" gives an ordered pair to compare."""
        match = self._FROM_TO.search(sentence)
        if not match:
            return None
        before = self._extract_numbers(match.group(1))
        after = self._extract_numbers(match.group(2))
        if before and after:
            return before[0], after[0]
        return None

    def _select_source_snippet(
        self,
        evidence: List[EvidenceUnit],
        direct_indices: set,
        derivation_indices: set,
        claim_text: str,
        claim_tokens: List[NumberToken],
        operand_values: set,
    ) -> Optional[str]:
        """Quote the evidence unit that actually supports this claim.

        Candidates are units that matched a claimed number or supplied a
        derivation operand; there is no unrelated word-overlap fallback.
        """
        candidates = direct_indices | derivation_indices
        if not candidates:
            return None
        claim_words = self._keywords(claim_text)
        best_index: Optional[int] = None
        best_score: Optional[Tuple[int, int, int, int, int]] = None

        for index in candidates:
            unit = evidence[index]
            matched = sum(
                1
                for token in claim_tokens
                if any(self._token_matches(token, ut) for ut in unit.tokens)
            )
            operand_hits = sum(
                1
                for value in operand_values
                if any(
                    abs(ut.value - value)
                    <= max(1e-9, 0.5 * 10 ** -ut.decimals)
                    for ut in unit.tokens
                )
            )
            overlap = len(claim_words & self._keywords(unit.body))
            score = (
                matched,
                operand_hits,
                overlap,
                1 if unit.kind == "table_row" else 0,
                -index,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_index = index

        return evidence[best_index].text if best_index is not None else None

    # ------------------------------------------------------------------
    # Claim splitting
    # ------------------------------------------------------------------

    _SEPARATOR_ROW = re.compile(r"\A\|?[\s:|\-]*\-[\s:|\-]*\|?\Z")

    def _split_claim_items(self, answer: str) -> List[Dict[str, Optional[str]]]:
        """Split prose into sentences and table rows, keeping each table's header.

        A separator row (|:---|---:|) is pure formatting and never a claim.
        """
        items: List[Dict[str, Optional[str]]] = []
        buffer: List[str] = []
        table_header: Optional[str] = None

        def flush() -> None:
            if not buffer:
                return
            text = " ".join(buffer).strip()
            buffer.clear()
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                sentence = sentence.strip()
                if len(sentence) > 10:
                    items.append({"text": sentence, "table_header": None})

        for line in answer.splitlines():
            stripped = line.strip()
            if not stripped:
                flush()
                table_header = None
                continue
            if stripped.startswith("|"):
                flush()
                if self._SEPARATOR_ROW.match(stripped):
                    continue
                if table_header is None:
                    table_header = stripped
                    if len(stripped) > 10:
                        items.append({"text": stripped, "table_header": None})
                    continue
                if len(stripped) > 10:
                    items.append({"text": stripped, "table_header": table_header})
            else:
                table_header = None
                buffer.append(stripped)
        flush()
        return items

    def _split_claims(self, answer: str) -> List[str]:
        return [item["text"] or "" for item in self._split_claim_items(answer)]

    # ------------------------------------------------------------------
    # Main verification
    # ------------------------------------------------------------------

    def verify_answer(
        self, answer: str, chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        claims: List[Dict[str, Any]] = []
        items = self._split_claim_items(answer)
        evidence = self._evidence_units(chunks)
        source_tokens = [token for unit in evidence for token in unit.tokens]
        amounts = self._amount_items(evidence)

        for item in items:
            sent = item["text"] or ""
            claim_tokens = self._extract_tokens(sent)
            sent_nums = [token.value for token in claim_tokens]
            has_math_word = bool(self.math_words_pattern.search(sent))
            has_operation = bool(self.operation_pattern.search(sent))
            explicit_calc = bool(self.calc_cue_pattern.search(sent))
            has_increase = bool(self.increase_pattern.search(sent))
            has_decrease = bool(self.decrease_pattern.search(sent))
            equations = self._extract_equations(sent)

            direct_indices: set = set()
            matched_claim_tokens: List[NumberToken] = []
            for token in claim_tokens:
                hits = {
                    index
                    for index, unit in enumerate(evidence)
                    if any(self._token_matches(token, source) for source in unit.tokens)
                }
                if hits:
                    matched_claim_tokens.append(token)
                    direct_indices.update(hits)
            matched_ids = {id(token) for token in matched_claim_tokens}
            missing = [
                token for token in claim_tokens if id(token) not in matched_ids
            ]
            operand_values: set = set()
            derivation_indices: set = set()

            status = "⚠️ Check Manually"
            details = "Semantic check needed."

            if not claim_tokens:
                # A math word ("total", "margin") is not a numeric claim on its own.
                status = "✅ No numeric claim"
                details = "This sentence contains no numbers, so nothing numeric was checked."

            elif equations:
                status, details = self._verify_equations(equations)

            else:
                direction_pair = self._direction_pair(sent)
                contradicted = False
                if direction_pair and (has_increase or has_decrease):
                    n1, n2 = direction_pair
                    if has_increase and n2 < n1:
                        contradicted = True
                        status = "⚠️ Contradicted"
                        details = f"Claimed increase, but {n2} is less than {n1}."
                    elif has_decrease and n2 > n1:
                        contradicted = True
                        status = "⚠️ Contradicted"
                        details = f"Claimed decrease, but {n2} is greater than {n1}."

                if not contradicted:
                    if not missing:
                        status = "✅ Verified"
                        if direction_pair and (has_increase or has_decrease):
                            details = "Numbers and direction match the source."
                        else:
                            details = "Numbers match the source exactly."
                    else:
                        allow_amount_derivation = has_operation or explicit_calc
                        (
                            traces,
                            remaining,
                            operand_values,
                            derivation_indices,
                        ) = self._derive_missing(
                            claim_tokens,
                            missing,
                            sent,
                            matched_claim_tokens,
                            evidence,
                            amounts,
                            allow_amount_derivation,
                        )
                        if not remaining:
                            status = "✅ Calculated (Verified Operands)"
                            details = (
                                "Stated result is derivable from source operands: "
                                + "; ".join(traces)
                                + "."
                            )
                        elif matched_claim_tokens:
                            status = "🧮 Partially Supported"
                            if traces:
                                missing_text = ", ".join(
                                    token.raw.strip() for token in remaining
                                )
                                details = (
                                    "Some numbers match the source; still unverified: "
                                    f"{missing_text}."
                                )
                            else:
                                details = "Some numbers match the source, but not all."
                        else:
                            computed_claim = (
                                has_math_word
                                or explicit_calc
                                or any(
                                    token.unit in ("percent", "point")
                                    for token in claim_tokens
                                )
                            )
                            status = "❌ Hallucination"
                            if computed_claim:
                                details = (
                                    "Calculated result cannot be produced from the "
                                    "source numbers."
                                )
                            else:
                                details = "Claimed numbers not found in retrieved context."

            source_snippet = self._select_source_snippet(
                evidence,
                direct_indices,
                derivation_indices,
                sent,
                claim_tokens,
                operand_values,
            )

            claims.append(
                {
                    "sentence": sent,
                    "status": status,
                    "details": details,
                    "source_snippet": (
                        source_snippet
                        if source_snippet
                        else "No supporting text found."
                    ),
                    "numbers_found": sent_nums,
                }
            )

        return {
            "is_fully_verified": all(c["status"].startswith("✅") for c in claims),
            "claims": claims,
        }
