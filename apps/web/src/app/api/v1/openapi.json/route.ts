import { json } from "@/lib/api";
import { openApiDocument } from "@/lib/openapi";

export function GET() {
  return json(openApiDocument());
}
