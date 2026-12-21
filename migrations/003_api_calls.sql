-- Every paid call to Claude. The spending limit is checked against the sum of cost_usd.
CREATE TABLE api_calls (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    called_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    model         TEXT NOT NULL,
    input_tokens  INTEGER,               -- NULL until the call finishes
    output_tokens INTEGER,
    cost_usd      NUMERIC(12, 8) NOT NULL   -- the worst case until the real cost is known
);
