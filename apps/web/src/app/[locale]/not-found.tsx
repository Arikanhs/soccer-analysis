import { useTranslations } from "next-intl";

import { Link } from "@/i18n/navigation";

export default function NotFound() {
  const t = useTranslations("notFound");
  return (
    <div className="space-y-4 py-12 text-center">
      <h1 className="font-heading text-2xl font-semibold">{t("title")}</h1>
      <Link href="/" className="text-primary hover:underline">
        {t("home")}
      </Link>
    </div>
  );
}
