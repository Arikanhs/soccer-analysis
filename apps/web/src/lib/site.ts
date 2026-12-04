/** The team name to show: the TEAM_NAME setting wins over roster.json (kept out of git). */
export function siteTeamName(): string | undefined {
  return process.env.TEAM_NAME?.trim() || undefined;
}
