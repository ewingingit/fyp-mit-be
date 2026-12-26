-- Synthesis-engine cache isolation (docs/soul-singerX.md §4.2 Phase 2):
-- * phrases.synthesis_engine records which renderer produced a stored phrase
--   (kokoro vs soulx) so the cache-reuse predicate never returns a Kokoro
--   render for a SoulX request (or vice versa).
-- * phrases.soulx_prompt_id records the clinician prompt used for a SoulX
--   render; cache reuse for SoulX additionally requires a matching prompt.

ALTER TABLE public.phrases ADD COLUMN IF NOT EXISTS synthesis_engine TEXT;
ALTER TABLE public.phrases ADD COLUMN IF NOT EXISTS soulx_prompt_id TEXT;

-- Existing rows predate SoulX and were produced by the Kokoro path.
UPDATE public.phrases SET synthesis_engine = 'kokoro' WHERE synthesis_engine IS NULL;

COMMENT ON COLUMN public.phrases.synthesis_engine IS 'Render engine that produced this phrase (kokoro or soulx). Backfilled to kokoro for pre-existing rows.';
COMMENT ON COLUMN public.phrases.soulx_prompt_id IS 'Clinician prompt id used for a SoulX render; null for Kokoro renders.';
