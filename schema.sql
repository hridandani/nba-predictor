-- Core schema for the NBA winner prediction app.
-- The ML target is:
-- home_win = 1 if the home team wins
-- home_win = 0 if the away team wins

create table if not exists teams (
  id text primary key,
  code text not null unique,
  name text not null unique,
  conference text,
  division text,
  city text,
  created_at timestamptz default now()
);

create table if not exists players (
  id text primary key,
  team_id text references teams(id),
  full_name text not null,
  first_name text,
  last_name text,
  position text,
  is_active boolean default true,
  created_at timestamptz default now()
);

create table if not exists games (
  id text primary key,
  season text not null,
  game_date date not null,
  tipoff_at timestamptz,
  status text,
  home_team_id text not null references teams(id),
  away_team_id text not null references teams(id),
  home_score integer,
  away_score integer,
  home_win boolean,
  is_playoff boolean default false,
  round text,
  source text,
  created_at timestamptz default now()
);

create index if not exists idx_games_date on games(game_date);
create index if not exists idx_games_home_team on games(home_team_id);
create index if not exists idx_games_away_team on games(away_team_id);

create table if not exists team_game_stats (
  id bigserial primary key,
  game_id text not null references games(id) on delete cascade,
  team_id text not null references teams(id),
  is_home boolean not null,
  offensive_rating numeric(6,2),
  defensive_rating numeric(6,2),
  pace numeric(6,2),
  effective_fg_pct numeric(6,3),
  rebound_rate numeric(6,3),
  turnover_rate numeric(6,3),
  free_throw_rate numeric(6,3),
  assists integer,
  rebounds integer,
  steals integer,
  blocks integer,
  turnovers integer,
  points integer,
  created_at timestamptz default now(),
  unique (game_id, team_id)
);

create index if not exists idx_team_game_stats_team on team_game_stats(team_id);
create index if not exists idx_team_game_stats_game on team_game_stats(game_id);

create table if not exists player_game_stats (
  id bigserial primary key,
  game_id text not null references games(id) on delete cascade,
  player_id text not null references players(id),
  team_id text not null references teams(id),
  minutes numeric(5,2),
  points integer,
  rebounds integer,
  assists integer,
  steals integer,
  blocks integer,
  turnovers integer,
  field_goal_attempts integer,
  field_goals_made integer,
  three_point_attempts integer,
  three_points_made integer,
  free_throw_attempts integer,
  free_throws_made integer,
  plus_minus integer,
  started boolean,
  created_at timestamptz default now(),
  unique (game_id, player_id)
);

create index if not exists idx_player_game_stats_player on player_game_stats(player_id);
create index if not exists idx_player_game_stats_game on player_game_stats(game_id);

create table if not exists injury_reports (
  id bigserial primary key,
  report_date date not null,
  game_id text references games(id) on delete set null,
  team_id text not null references teams(id),
  player_id text references players(id) on delete set null,
  player_name text not null,
  status text not null,
  reason text,
  source text,
  created_at timestamptz default now()
);

create index if not exists idx_injury_reports_date on injury_reports(report_date);
create index if not exists idx_injury_reports_team on injury_reports(team_id);

create table if not exists training_examples (
  id bigserial primary key,
  game_id text not null unique references games(id) on delete cascade,
  season text not null,
  game_date date not null,
  home_team_id text not null references teams(id),
  away_team_id text not null references teams(id),
  offense_diff numeric(8,4),
  defense_diff numeric(8,4),
  pace_diff numeric(8,4),
  last_five_margin_diff numeric(8,4),
  last_five_wins_diff numeric(8,4),
  venue_diff numeric(8,4),
  injury_diff numeric(8,4),
  head_to_head_diff numeric(8,4),
  star_diff numeric(8,4),
  rest_diff numeric(8,4),
  home_win boolean not null,
  created_at timestamptz default now()
);

create index if not exists idx_training_examples_date on training_examples(game_date);
create index if not exists idx_training_examples_season on training_examples(season);

create table if not exists predictions (
  id bigserial primary key,
  game_id text references games(id) on delete set null,
  requested_at timestamptz default now(),
  requested_for_date date,
  home_team_id text not null references teams(id),
  away_team_id text not null references teams(id),
  predicted_winner_team_id text not null references teams(id),
  home_win_probability numeric(6,4),
  projected_home_score integer,
  projected_away_score integer,
  model_version text,
  source text
);

create index if not exists idx_predictions_requested_at on predictions(requested_at);
