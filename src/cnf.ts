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
];

export const DEFAULT_SAMPLE = SAMPLE_PROBLEMS[2]!;
