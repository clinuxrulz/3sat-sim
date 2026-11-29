export type Literal = {
  /** 0-based variable index. */
  variable: number;
  positive: boolean;
};

export type Clause = [Literal, Literal, Literal];

export type Cnf = {
  numVars: number;
  clauses: Clause[];
  name: string;
};

export type ParseSuccess = {
  ok: true;
  cnf: Cnf;
  warnings: string[];
};

export type ParseFailure = {
  ok: false;
  error: string;
};

export type ParseResult = ParseSuccess | ParseFailure;

type Token = { value: number; line: number };

function tokenize(text: string): { tokens: Token[]; header: { vars: number; clauses: number } | null; error?: string } {
  const tokens: Token[] = [];
  let header: { vars: number; clauses: number } | null = null;

  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/);
  for (let lineIndex = 0; lineIndex < lines.length; lineIndex++) {
    const line = lines[lineIndex]!;
    const lineNumber = lineIndex + 1;

    // DIMACS comments and the occasional '%' terminator.
    if (/^\s*(c\b|%)/i.test(line)) continue;

    const headerMatch = /^\s*p\s+cnf\s+(\d+)\s+(\d+)/i.exec(line);
    if (headerMatch) {
      if (header) {
        return { tokens, header, error: `duplicate header on line ${lineNumber}` };
      }
      header = { vars: Number(headerMatch[1]), clauses: Number(headerMatch[2]) };
      // A header line is not part of the clause stream.
      if (line.slice(headerMatch[0].length).trim() !== "") {
        return { tokens, header, error: `unexpected text after the header on line ${lineNumber}` };
      }
      continue;
    }

    if (line.trim() === "") continue;

    for (const raw of line.trim().split(/\s+/)) {
      const value = Number(raw);
      if (!Number.isInteger(value)) {
        return { tokens, header, error: `line ${lineNumber}: "${raw}" is not an integer` };
      }
      tokens.push({ value, line: lineNumber });
    }
  }

  return { tokens, header };
}

/**
 * Parses DIMACS CNF, with or without a `p cnf` header. Clauses must have
 * exactly three distinct literals; tautologies and shorter clauses are
 * skipped with a warning because they contribute no forbidden 3D corner.
 */
export function parseCnf(text: string, name = "custom"): ParseResult {
  const { tokens, header, error } = tokenize(text);
  if (error) return { ok: false, error };

  const warnings: string[] = [];
  const clauses: Clause[] = [];
  let current: Token[] = [];
  let clauseLine = 0;

  const finishClause = (line: number): string | null => {
    if (current.length === 0) return null;
    if (current.length !== 3) {
      warnings.push(`line ${line}: clause has ${current.length} literals and was skipped (3SAT needs exactly 3)`);
      current = [];
      return null;
    }

    const seen = new Map<number, boolean>();
    const literals: Literal[] = [];
    for (const token of current) {
      const variable = Math.abs(token.value) - 1;
      const positive = token.value > 0;
      if (variable < 0) {
        current = [];
        return `line ${token.line}: 0 cannot be a variable`;
      }
      const previous = seen.get(variable);
      if (previous !== undefined && previous !== positive) {
        warnings.push(`line ${line}: tautological clause on variable ${variable + 1} was skipped`);
        current = [];
        return null;
      }
      if (previous === undefined) {
        seen.set(variable, positive);
        literals.push({ variable, positive });
      }
    }

    if (literals.length !== 3) {
      warnings.push(`line ${line}: clause repeats a literal and was skipped (3SAT needs 3 distinct variables)`);
      current = [];
      return null;
    }

    clauses.push(literals as Clause);
    current = [];
    return null;
  };

  for (const token of tokens) {
    if (current.length === 0) clauseLine = token.line;
    if (token.value === 0) {
      const problem = finishClause(clauseLine);
      if (problem) return { ok: false, error: problem };
    } else {
      current.push(token);
    }
  }

  if (current.length > 0) {
    return { ok: false, error: `line ${clauseLine}: clause is missing its terminating 0` };
  }

  if (clauses.length === 0) {
    return {
      ok: false,
      error:
        warnings.length > 0
          ? `${warnings[0]} (no valid 3-literal clauses left)`
          : "no clauses found",
    };
  }

  let maxVar = 0;
  for (const clause of clauses) {
    for (const literal of clause) maxVar = Math.max(maxVar, literal.variable);
  }

  const numVars = header?.vars ?? maxVar;
  if (numVars < 1) return { ok: false, error: "the problem has no variables" };
  if (maxVar >= numVars) {
    return {
      ok: false,
      error: `clause variable ${maxVar + 1} is outside the declared range 1..${numVars}`,
    };
  }

  if (header && header.clauses !== clauses.length) {
    warnings.push(`header declares ${header.clauses} clauses, parsed ${clauses.length}`);
  }

  return { ok: true, cnf: { numVars, clauses, name }, warnings };
}

/**
 * The falsifying corner of a clause in ±1 coordinates: a positive literal is
 * false at -1, a negative literal at +1. Unmentioned variables are free; the
 * shader repels from the nearest point in that forbidden subcube.
 */
export function clauseCorner(clause: Clause): { variable: number; value: number }[] {
  return clause.map((literal) => ({
    variable: literal.variable,
    value: literal.positive ? -1 : 1,
  }));
}

export type SampleProblem = {
  id: string;
  name: string;
  text: string;
};

export const SAMPLE_PROBLEMS: SampleProblem[] = [
  {
    id: "tiny",
    name: "Tiny · 3 vars, 2 clauses",
    text: `c Two clauses, easy to read in the slice view
p cnf 3 2
1 2 3 0
-1 -2 -3 0
`,
  },
  {
    id: "unsat-3",
    name: "Unsat · every 3-var corner",
    text: `c All eight clauses over three variables: unsatisfiable
p cnf 3 8
1 2 3 0
1 2 -3 0
1 -2 3 0
1 -2 -3 0
-1 2 3 0
-1 2 -3 0
-1 -2 3 0
-1 -2 -3 0
`,
  },
  {
    id: "planted-8",
    name: "Planted · 8 vars, 16 clauses",
    text: `c A random instance with a planted satisfying assignment
p cnf 8 16
-7 -8 -4 0
-1 -2 -8 0
-2 -5 3 0
-7 -4 -1 0
-7 -6 -4 0
-6 -8 -4 0
-2 -7 -5 0
3 -1 -8 0
-5 3 -2 0
-7 -4 -6 0
-1 -2 -5 0
-2 -6 -8 0
-4 -2 -5 0
-6 -4 -1 0
-7 -2 -4 0
-8 -2 3 0
`,
  },
  {
    id: "random-10",
    name: "Random · 10 vars, 24 clauses",
    text: `c Uniform random clauses — may be satisfiable or not
p cnf 10 24
-8 3 4 0
-2 -3 5 0
-5 8 -7 0
10 -4 -1 0
-5 -6 2 0
5 1 -7 0
6 -7 4 0
-7 -4 -1 0
5 -2 10 0
-2 1 -7 0
2 -1 -6 0
10 4 -5 0
-5 -1 7 0
-10 7 -6 0
7 9 -8 0
-3 8 -1 0
-1 3 -5 0
-4 -5 7 0
-5 -6 7 0
-9 3 -10 0
-2 10 1 0
-7 5 -2 0
-10 8 -3 0
5 -3 9 0
`,
  },
  {
    id: "planted-12",
    name: "Planted · 12 vars, 30 clauses",
    text: `c A denser planted instance
p cnf 12 30
6 -7 -8 0
6 11 -5 0
11 -5 3 0
6 2 -8 0
12 4 -8 0
-9 4 2 0
12 6 3 0
6 3 -1 0
-7 -9 11 0
10 -7 6 0
11 3 4 0
-1 4 10 0
10 6 4 0
3 -9 6 0
2 -5 6 0
3 -9 -8 0
-7 11 -1 0
11 3 4 0
12 -1 11 0
12 11 -8 0
-1 2 10 0
12 3 -7 0
-1 -9 3 0
-9 6 2 0
2 11 -5 0
-5 -9 4 0
-8 10 -7 0
10 -1 4 0
11 6 12 0
6 12 3 0
`,
  },
  {
    id: "planted-16",
    name: "Planted · 16 vars, 40 clauses",
    text: `c A larger planted instance for the higher-dimensional view
p cnf 16 40
-14 16 -7 0
6 11 -1 0
-4 9 -7 0
16 -7 9 0
3 16 15 0
15 -13 -10 0
-14 9 6 0
6 -4 3 0
-8 -4 9 0
-14 -4 3 0
16 11 15 0
12 -10 -13 0
9 -2 -5 0
-13 6 -4 0
16 -5 -4 0
-4 3 -7 0
9 -10 16 0
16 -7 6 0
9 -8 -10 0
3 16 -2 0
-2 9 -1 0
15 -14 -4 0
-1 -13 -2 0
-14 -4 9 0
-14 -2 16 0
16 -4 11 0
-8 11 -5 0
12 -1 -8 0
-1 -5 9 0
-1 -10 -8 0
-13 16 -10 0
-13 -5 9 0
-8 -2 -1 0
-5 -8 12 0
-4 -2 -7 0
-10 6 -14 0
11 -7 15 0
3 -8 -5 0
11 -4 3 0
-5 -2 -4 0
`,
  },
  {
    id: "hard-24",
    name: "Hard · 24 vars, 102 clauses",
    text: `p cnf 24 102
-18 3 24 0
-5 14 -13 0
-6 8 -13 0
23 24 12 0
-5 -8 -13 0
-15 -6 -16 0
7 -4 11 0
8 14 -15 0
-8 17 1 0
20 -21 -19 0
-12 -7 9 0
20 -2 -10 0
15 -22 8 0
-19 23 18 0
-24 -12 5 0
17 14 10 0
-24 -2 -3 0
-24 8 -23 0
-7 -5 -11 0
-22 -17 1 0
-14 11 -7 0
-13 17 -21 0
22 2 17 0
24 5 23 0
18 8 -22 0
-7 17 1 0
19 13 -14 0
22 1 -23 0
15 17 -24 0
4 -12 18 0
-9 -18 -23 0
3 10 -9 0
-19 -21 -22 0
-2 -8 -17 0
19 -10 14 0
-23 4 18 0
2 21 4 0
15 13 -22 0
20 10 4 0
-2 -11 6 0
-7 -20 13 0
-20 -24 -14 0
19 -5 -18 0
-12 -18 -2 0
22 -1 24 0
-22 -12 21 0
16 -2 7 0
-21 -22 -24 0
1 -19 2 0
-12 4 2 0
-1 11 -5 0
-6 -1 17 0
3 23 -12 0
5 2 7 0
-17 -11 4 0
-2 14 -6 0
-9 -8 -2 0
-24 3 -21 0
22 15 -3 0
-3 11 -21 0
-21 3 11 0
-10 13 5 0
18 -13 -22 0
22 7 3 0
-18 19 -24 0
18 22 -21 0
-19 18 8 0
24 -1 18 0
-5 -4 8 0
8 7 -23 0
-12 -24 13 0
-16 10 -20 0
-1 -15 -4 0
13 20 3 0
21 13 -15 0
-7 20 23 0
1 -14 -18 0
1 23 -8 0
-5 -18 -17 0
-9 23 5 0
13 19 -1 0
9 15 2 0
-16 8 -15 0
-10 -1 6 0
14 -18 -5 0
-6 -17 -18 0
6 21 -3 0
5 19 23 0
-3 -22 -19 0
-23 20 -10 0
-1 24 6 0
-4 -1 -11 0
-5 -21 8 0
12 -22 -7 0
21 7 -20 0
-13 4 -12 0
8 -18 23 0
11 15 6 0
23 7 13 0
8 18 15 0
-4 -21 24 0
-15 10 -24 0
`,
  },
  {
    id: "hard-28",
    name: "Hard · 28 vars, 119 clauses",
    text: `p cnf 28 119
-15 -11 5 0
13 -2 -28 0
-6 -7 -28 0
-11 -9 -2 0
-24 -19 27 0
-10 -8 21 0
8 -12 -25 0
-20 22 26 0
12 -10 20 0
-20 1 26 0
28 24 -17 0
-12 7 15 0
17 -3 13 0
12 21 20 0
27 6 8 0
-16 21 -2 0
-25 -16 27 0
6 11 -14 0
7 6 -5 0
1 20 16 0
-1 20 6 0
-12 26 13 0
-21 23 27 0
-13 7 9 0
-6 -15 -21 0
-18 -19 25 0
1 13 -24 0
20 -5 8 0
21 7 -3 0
4 -1 -22 0
-27 21 8 0
-13 -17 -15 0
27 -25 -14 0
-7 -10 -20 0
14 11 27 0
-18 -16 -14 0
24 -23 27 0
-8 -27 -21 0
-19 10 -21 0
23 14 19 0
13 -9 -23 0
17 10 -25 0
-14 -25 1 0
7 -16 -12 0
28 -8 10 0
-14 21 -28 0
-21 12 -9 0
-26 -6 28 0
18 23 16 0
-10 -8 -7 0
15 8 6 0
28 -27 17 0
1 17 -2 0
15 -27 -6 0
-8 -14 -13 0
-28 -11 -15 0
6 -7 -16 0
-9 -18 2 0
20 -10 4 0
-20 -14 -6 0
3 18 27 0
-23 1 3 0
-9 -24 -2 0
-3 2 -6 0
14 -15 5 0
-24 19 8 0
17 21 11 0
21 -3 27 0
15 -27 26 0
-24 -19 10 0
-28 20 -1 0
5 10 9 0
22 12 23 0
-19 17 -9 0
4 -20 -5 0
-23 -14 -26 0
9 12 -7 0
-7 4 -6 0
-13 -23 -28 0
-3 23 -24 0
-13 -14 -24 0
-8 -7 -26 0
8 1 23 0
-27 -8 10 0
24 -20 -22 0
7 -14 -25 0
-21 11 6 0
-16 2 22 0
28 10 5 0
-23 -4 10 0
-1 -24 16 0
-13 -5 9 0
5 17 -6 0
11 -26 -27 0
21 2 -4 0
-6 14 21 0
10 -3 -15 0
14 -25 -28 0
4 9 5 0
-6 -22 20 0
-19 -26 28 0
-13 7 -10 0
10 -6 -7 0
10 -4 15 0
20 2 28 0
-10 12 11 0
-19 6 -26 0
6 11 -13 0
-18 25 27 0
-6 -8 23 0
-28 -10 6 0
-25 -20 23 0
-26 -20 13 0
-18 -15 -21 0
-18 -28 27 0
11 -22 13 0
26 -21 5 0
23 4 15 0
9 -8 -18 0
`,
  },
  {
    id: "hard-32",
    name: "Hard · 32 vars, 160 clauses",
    text: `p cnf 32 160
-22 12 1 0
-16 23 -10 0
-11 -23 20 0
-30 16 -27 0
-21 -30 -11 0
-3 5 30 0
-12 14 28 0
-32 -3 -20 0
25 28 24 0
-13 3 6 0
9 28 -13 0
28 14 12 0
-3 31 -17 0
-8 -18 -30 0
26 16 27 0
25 30 -14 0
-20 15 13 0
4 -7 -15 0
14 6 19 0
-30 25 -6 0
-19 2 -13 0
-28 26 18 0
-29 -27 1 0
21 -25 -3 0
-6 5 -21 0
-19 12 -25 0
20 10 -27 0
22 1 15 0
20 17 -18 0
-16 -9 -11 0
-16 -6 -27 0
11 5 19 0
31 -6 9 0
-22 -24 23 0
11 -22 8 0
4 -11 20 0
28 21 -11 0
-7 27 -21 0
-8 -9 1 0
7 -12 -8 0
-30 1 -31 0
13 10 -21 0
23 6 -27 0
25 -12 4 0
-15 4 19 0
-4 9 -21 0
21 -7 -5 0
-18 4 26 0
20 -26 8 0
18 -3 -2 0
-29 -22 -13 0
23 22 -18 0
-30 2 6 0
-25 8 10 0
-11 -30 -16 0
-9 -31 28 0
13 12 24 0
-2 -31 -5 0
29 11 -31 0
12 22 -9 0
-1 2 12 0
-29 -7 -24 0
11 23 30 0
19 6 -16 0
-1 25 -23 0
14 -15 -1 0
11 -22 12 0
4 24 -25 0
-4 -2 28 0
30 23 -26 0
17 -22 -16 0
-15 29 32 0
31 -27 -12 0
20 24 31 0
19 14 -5 0
28 13 30 0
-22 -30 -29 0
16 -4 28 0
29 21 -10 0
-26 -32 -17 0
9 11 24 0
-2 -24 5 0
10 15 -32 0
17 -15 4 0
-20 -12 8 0
6 23 1 0
-1 -23 7 0
-6 -4 -30 0
21 27 -3 0
-9 -16 25 0
7 -25 31 0
-18 -21 25 0
-29 18 -5 0
-9 -10 24 0
-20 7 -16 0
-24 8 10 0
23 24 26 0
25 27 -13 0
-6 11 -16 0
-26 15 10 0
-30 27 -31 0
8 13 17 0
6 24 7 0
28 -15 18 0
27 29 -4 0
-4 25 -14 0
-13 -3 -16 0
-16 15 -17 0
30 28 -17 0
-6 -16 32 0
10 -19 14 0
-3 8 1 0
20 -1 25 0
17 -31 21 0
-11 -31 -13 0
-18 13 20 0
-32 -28 11 0
9 17 -20 0
-2 -30 31 0
-2 17 23 0
-22 -23 -24 0
-3 -6 -7 0
-12 24 -30 0
12 29 -23 0
-21 -23 31 0
2 -4 5 0
10 -13 -6 0
-2 -3 -19 0
6 -30 22 0
4 -21 32 0
16 -11 9 0
2 -23 -27 0
-14 -28 -10 0
-2 29 -17 0
-6 -28 15 0
-22 -14 -19 0
4 -24 -25 0
15 29 -3 0
6 30 18 0
-29 -21 16 0
7 -30 12 0
12 -19 -5 0
-31 -16 29 0
-23 9 -28 0
-3 8 24 0
-20 -19 14 0
-3 24 14 0
7 3 -6 0
-7 9 21 0
6 -3 -18 0
-29 -20 -31 0
23 -19 28 0
-29 3 31 0
-13 1 -4 0
5 8 7 0
-9 31 -32 0
-11 -23 4 0
16 -5 28 0
27 -3 -19 0
27 -20 -10 0
`,
  },
];

export const DEFAULT_SAMPLE = SAMPLE_PROBLEMS[2]!;
