CREATE TABLE "events" (
	"match_id" text NOT NULL,
	"id" text NOT NULL,
	"seq" integer NOT NULL,
	"type" text NOT NULL,
	"team" text NOT NULL,
	"player" text,
	"doc" jsonb NOT NULL,
	CONSTRAINT "events_match_id_id_pk" PRIMARY KEY("match_id","id")
);
--> statement-breakpoint
CREATE TABLE "match_participants" (
	"match_id" text NOT NULL,
	"ref" text NOT NULL,
	"team" text NOT NULL,
	"player_id" text,
	"shirt_number" smallint,
	"role" text NOT NULL,
	CONSTRAINT "match_participants_match_id_ref_pk" PRIMARY KEY("match_id","ref")
);
--> statement-breakpoint
CREATE TABLE "match_positions" (
	"match_id" text PRIMARY KEY NOT NULL,
	"doc" jsonb NOT NULL
);
--> statement-breakpoint
CREATE TABLE "matches" (
	"match_id" text PRIMARY KEY NOT NULL,
	"date" date NOT NULL,
	"synthetic" boolean NOT NULL,
	"competition" text,
	"opponent_name" text NOT NULL,
	"score_us" smallint NOT NULL,
	"score_opponent" smallint NOT NULL,
	"coverage_pct" double precision NOT NULL,
	"doc" jsonb NOT NULL,
	"stats_doc" jsonb NOT NULL,
	"version" integer DEFAULT 1 NOT NULL,
	"content_hash" text NOT NULL,
	"imported_at" timestamp with time zone DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE TABLE "player_match_stats" (
	"match_id" text NOT NULL,
	"ref" text NOT NULL,
	"team" text NOT NULL,
	"player_id" text,
	"observed_min" double precision NOT NULL,
	"counts" jsonb NOT NULL,
	"per44" jsonb NOT NULL,
	"distance" jsonb NOT NULL,
	CONSTRAINT "player_match_stats_match_id_ref_pk" PRIMARY KEY("match_id","ref")
);
--> statement-breakpoint
CREATE TABLE "players" (
	"player_id" text PRIMARY KEY NOT NULL,
	"display_name" text NOT NULL,
	"shirt_number" smallint,
	"positions" text[] NOT NULL,
	"active" boolean NOT NULL,
	"updated_at" timestamp with time zone DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE TABLE "team" (
	"id" smallint PRIMARY KEY DEFAULT 1 NOT NULL,
	"name" text NOT NULL,
	"updated_at" timestamp with time zone DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE TABLE "team_match_stats" (
	"match_id" text NOT NULL,
	"team" text NOT NULL,
	"goals" smallint NOT NULL,
	"possession_pct" double precision,
	"counts" jsonb NOT NULL,
	CONSTRAINT "team_match_stats_match_id_team_pk" PRIMARY KEY("match_id","team")
);
--> statement-breakpoint
ALTER TABLE "events" ADD CONSTRAINT "events_match_id_matches_match_id_fk" FOREIGN KEY ("match_id") REFERENCES "public"."matches"("match_id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "match_participants" ADD CONSTRAINT "match_participants_match_id_matches_match_id_fk" FOREIGN KEY ("match_id") REFERENCES "public"."matches"("match_id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "match_participants" ADD CONSTRAINT "match_participants_player_id_players_player_id_fk" FOREIGN KEY ("player_id") REFERENCES "public"."players"("player_id") ON DELETE no action ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "match_positions" ADD CONSTRAINT "match_positions_match_id_matches_match_id_fk" FOREIGN KEY ("match_id") REFERENCES "public"."matches"("match_id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "player_match_stats" ADD CONSTRAINT "player_match_stats_match_id_matches_match_id_fk" FOREIGN KEY ("match_id") REFERENCES "public"."matches"("match_id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "player_match_stats" ADD CONSTRAINT "player_match_stats_player_id_players_player_id_fk" FOREIGN KEY ("player_id") REFERENCES "public"."players"("player_id") ON DELETE no action ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "team_match_stats" ADD CONSTRAINT "team_match_stats_match_id_matches_match_id_fk" FOREIGN KEY ("match_id") REFERENCES "public"."matches"("match_id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
CREATE INDEX "events_match_seq_idx" ON "events" USING btree ("match_id","seq");--> statement-breakpoint
CREATE INDEX "events_player_idx" ON "events" USING btree ("player");--> statement-breakpoint
CREATE INDEX "match_participants_player_idx" ON "match_participants" USING btree ("player_id");--> statement-breakpoint
CREATE INDEX "matches_date_idx" ON "matches" USING btree ("date");--> statement-breakpoint
CREATE INDEX "player_match_stats_player_idx" ON "player_match_stats" USING btree ("player_id");