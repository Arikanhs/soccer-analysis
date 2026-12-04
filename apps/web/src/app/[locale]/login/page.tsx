import { getTranslations } from "next-intl/server";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { safeNextPath, stubLoginEnabled } from "@/lib/auth";

import { login } from "../actions";

type Props = { searchParams: Promise<{ next?: string }> };

export default async function LoginPage({ searchParams }: Props) {
  const t = await getTranslations("login");
  const { next } = await searchParams;
  const enabled = stubLoginEnabled();
  return (
    <Card className="mx-auto max-w-sm">
      <CardHeader>
        <CardTitle>
          <h1 className="font-heading text-xl font-semibold">{t("title")}</h1>
        </CardTitle>
        <CardDescription>{t("intro")}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {enabled ? (
          <form action={login} className="grid gap-2">
            <input type="hidden" name="next" value={safeNextPath(next)} />
            <Button type="submit" name="role" value="player" size="lg">
              {t("asPlayer")}
            </Button>
            <Button type="submit" name="role" value="admin" size="lg" variant="outline">
              {t("asAdmin")}
            </Button>
            <p className="pt-2 text-xs text-muted-foreground">{t("stubNote")}</p>
          </form>
        ) : (
          <p className="text-sm text-muted-foreground">{t("disabled")}</p>
        )}
      </CardContent>
    </Card>
  );
}
