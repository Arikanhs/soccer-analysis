# @saha/contract

The data contract between the ML pipeline and the website. It's generated from the Pydantic models in `ml/saha_ml/schemas/`.

**Don't edit `schema/` or `src/generated/` by hand.** Run `make contract` to regenerate them.

| Path | Contents |
|---|---|
| `src/generated/contract.ts` | zod validators and TypeScript types for every published file |
| `src/helpers.ts` | `mirror()`, `normalize()` and `youtubeMoment()` |
| `schema/*.schema.json` | JSON Schema (draft 2020-12) |
| `fixtures/` | Three synthetic matches with invented players, rebuilt by `make fixtures` |

```ts
import { MatchDoc, youtubeMoment } from "@saha/contract";
import raw from "@saha/contract/fixtures/fixture-demo-001/match.json";

const match = MatchDoc.parse(raw);
const { videoId, seconds } = youtubeMoment(match, 1, 754.5);
```

Conventions, the event table and the duel rules are in [docs/data-contract.md](../../docs/data-contract.md).
