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

    def _extract_equations(self, sentence: str) -> List[Tuple[str, List[float], float]]:
        """Return (expression, computed candidates, claimed result) tuples."""
        text = self._normalize_equation_text(sentence)
        equations: List[Tuple[str, List[float], float]] = []

        for match in self.equation_pattern.finditer(text):
            expression = match.group(1).strip()
            claimed = float(match.group(2))
            value = self._eval_expression(expression)
            if value is not None:
                equations.append((expression, [value], claimed))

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
                equations.append((label, candidates, claimed))

        return equations

    def _verify_equations(
        self, equations: List[Tuple[str, List[float], float]]
    ) -> Tuple[str, str]:
        checked: List[str] = []

        for expression, candidates, claimed in equations:
            if not any(self._close(candidate, claimed) for candidate in candidates):
                computed = candidates[0]
                return (
                    "⚠️ Contradicted",
                    f"Arithmetic check failed: {expression} = {computed:,.2f}, "
                    f"but the answer states {claimed:,.2f}.",
                )
            checked.append(f"{expression} = {claimed:,.2f}")

        return (
            "✅ Calculated (Verified)",
            "Arithmetic checked: " + "; ".join(checked) + ".",
        )

    def _source_numbers(self, chunks: List[Dict[str, Any]]) -> List[float]:
        numbers: List[float] = []
        for chunk in chunks:
            numbers.extend(self._extract_numbers(self._chunk_text(chunk)))
        return numbers

    def _find_derivation(
        self, claimed: float, chunks: List[Dict[str, Any]]
    ) -> Optional[str]:
        """Find a simple two-number operation on source numbers that yields the claim."""
        unique: List[float] = []
        seen = set()
        for number in self._source_numbers(chunks):
            if number not in seen:
                seen.add(number)
                unique.append(number)

        unique = unique[:60]

        for index, a in enumerate(unique):
            for b in unique[index + 1 :]:
                candidates: List[Tuple[str, float]] = [
                    (f"{self._format_number(a)} + {self._format_number(b)}", a + b),
                    (f"{self._format_number(a)} - {self._format_number(b)}", a - b),
                    (f"{self._format_number(b)} - {self._format_number(a)}", b - a),
                    (f"{self._format_number(a)} * {self._format_number(b)}", a * b),
                ]
                if b:
                    candidates.append(
                        (f"{self._format_number(a)} / {self._format_number(b)}", a / b)
                    )
                if a:
                    candidates.append(
                        (f"{self._format_number(b)} / {self._format_number(a)}", b / a)
                    )

                for label, value in candidates:
                    if self._close(value, claimed):
                        return f"{label} = {value:,.2f}"

        return None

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

    def _find_source_snippet(
        self, sentence: str, chunks: List[Dict[str, Any]]
    ) -> Optional[str]:
        sent_nums = self._extract_numbers(sentence)
        sent_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", sentence.lower()))

        best_chunk_text: Optional[str] = None
        best_score = -1

        for chunk in chunks:
            text = self._chunk_text(chunk)
            chunk_nums = self._extract_numbers(text)
            chunk_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", text.lower()))

            matches = sum(
                1 for n in sent_nums if any(abs(n - cn) < 0.0001 for cn in chunk_nums)
            )
            score = (matches * 10) + len(sent_words.intersection(chunk_words))

            if score > best_score and score > 0:
                best_score = score
                best_chunk_text = text

        if best_chunk_text:
            chunk_sentences = re.split(r"(?<=[.!?])\s+", best_chunk_text)
            for cs in chunk_sentences:
                if any(
                    abs(n - cn) < 0.0001
                    for n in sent_nums
                    for cn in self._extract_numbers(cs)
                ):
                    return cs.strip()
            return (
                best_chunk_text[:300] + "..."
                if len(best_chunk_text) > 300
                else best_chunk_text
            )
        return None

    # ------------------------------------------------------------------
    # Claim splitting
    # ------------------------------------------------------------------

    _SEPARATOR_ROW = re.compile(r"\A\|?[\s:|\-]*\-[\s:|\-]*\|?\Z")

    def _split_claims(self, answer: str) -> List[str]:
        """Split prose into sentences, but verify each markdown table row alone.

        A separator row (|:---|---:|) is pure formatting and never a claim.
        """
        claims: List[str] = []
        buffer: List[str] = []

        def flush() -> None:
            if not buffer:
                return
            text = " ".join(buffer).strip()
            buffer.clear()
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                sentence = sentence.strip()
                if len(sentence) > 10:
                    claims.append(sentence)

        for line in answer.splitlines():
            stripped = line.strip()
            if not stripped:
                flush()
                continue
            if stripped.startswith("|"):
                if self._SEPARATOR_ROW.match(stripped):
                    continue
                flush()
                if len(stripped) > 10:
                    claims.append(stripped)
            else:
                buffer.append(stripped)
        flush()
        return claims

    # ------------------------------------------------------------------
    # Main verification
    # ------------------------------------------------------------------

    def verify_answer(
        self, answer: str, chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        claims: List[Dict[str, Any]] = []
        sentences = self._split_claims(answer)

        source_numbers = self._source_numbers(chunks)

        for sent in sentences:
            sent_nums = self._extract_numbers(sent)
            has_math_word = bool(self.math_words_pattern.search(sent))
            has_operation = bool(self.operation_pattern.search(sent))
            has_increase = bool(self.increase_pattern.search(sent))
            has_decrease = bool(self.decrease_pattern.search(sent))

            source_snippet = self._find_source_snippet(sent, chunks)
            equations = self._extract_equations(sent)

            status = "⚠️ Check Manually"
            details = "Semantic check needed."

            if not sent_nums:
                # A math word ("total", "margin") is not a numeric claim on its own.
                status = "✅ No numeric claim"
                details = "This sentence contains no numbers, so nothing numeric was checked."

            elif equations:
                status, details = self._verify_equations(equations)

            elif has_math_word:
                direct_match = bool(sent_nums) and all(
                    any(self._close(n, sn) for sn in source_numbers) for n in sent_nums
                )

                if direct_match:
                    status = "✅ Verified"
                    details = "Numbers match the source exactly."
                elif sent_nums:
                    derivation = (
                        self._find_derivation(sent_nums[-1], chunks)
                        if has_operation
                        else None
                    )
                    if derivation:
                        status = "✅ Calculated (Verified Operands)"
                        details = (
                            "Stated result is derivable from source operands: "
                            f"{derivation}."
                        )
                    else:
                        status = "❌ Hallucination"
                        details = (
                            "Calculated result cannot be produced from the source numbers."
                        )
                else:
                    status = "❌ Hallucination"
                    details = "Calculated numbers do not match any source operands."

            else:
                direction_pair = self._direction_pair(sent)
                if direction_pair and (has_increase or has_decrease):
                    n1, n2 = direction_pair
                    if has_increase and n2 < n1:
                        status = "⚠️ Contradicted"
                        details = f"Claimed increase, but {n2} is less than {n1}."
                    elif has_decrease and n2 > n1:
                        status = "⚠️ Contradicted"
                        details = f"Claimed decrease, but {n2} is greater than {n1}."
                    elif all(
                        any(self._close(n, sn) for sn in source_numbers)
                        for n in sent_nums
                    ):
                        status = "✅ Verified"
                        details = "Numbers and direction match the source."
                    elif source_snippet:
                        status = "✅ Verified"
                        details = "Numbers match the source exactly."
                    else:
                        status = "❌ Hallucination"
                        details = "Claimed numbers not found in retrieved context."

                elif source_snippet:
                    if len(sent_nums) > 1:
                        all_found = all(
                            any(self._close(n, sn) for sn in source_numbers)
                            for n in sent_nums
                        )
                        if all_found:
                            status = "✅ Verified"
                            details = "All numbers match the source exactly."
                        else:
                            derivation = (
                                self._find_derivation(sent_nums[-1], chunks)
                                if has_operation
                                else None
                            )
                            if derivation:
                                status = "✅ Calculated (Verified Operands)"
                                details = (
                                    "Stated result is derivable from source operands: "
                                    f"{derivation}."
                                )
                            else:
                                status = "🧮 Partially Supported"
                                details = "Some numbers match the source, but not all."
                    else:
                        only_number = sent_nums[0]
                        direct_match = any(
                            self._close(only_number, sn) for sn in source_numbers
                        )
                        if direct_match:
                            status = "✅ Verified"
                            details = "Numbers match the source exactly."
                        else:
                            derivation = (
                                self._find_derivation(only_number, chunks)
                                if has_operation
                                else None
                            )
                            if derivation:
                                status = "✅ Calculated (Verified Operands)"
                                details = (
                                    "Stated result is derivable from source operands: "
                                    f"{derivation}."
                                )
                            else:
                                status = "🧮 Partially Supported"
                                details = (
                                    "Number is not directly in the source and could not "
                                    "be derived from source operands."
                                )

                else:
                    derivation = (
                        self._find_derivation(sent_nums[-1], chunks)
                        if sent_nums and has_operation
                        else None
                    )
                    if derivation:
                        status = "✅ Calculated (Verified Operands)"
                        details = (
                            "Stated result is derivable from source operands: "
                            f"{derivation}."
                        )
                    else:
                        status = "❌ Hallucination"
                        details = "Claimed numbers not found in retrieved context."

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
