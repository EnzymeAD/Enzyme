// RUN: %eopt %s -split-input-file -verify-diagnostics

func.func @square(%x: f32) -> f32 {
  return %x : f32
}

// expected-error @below {{'missing' does not reference a function}}
enzyme.split_rule_set @missing_split_rules for @missing {
}

// -----

func.func @square(%x: f32) -> f32 {
  return %x : f32
}

enzyme.split_rule_set @square_split_rules for @square {
  enzyme.split_rule @rule_0 {
    enzyme.yield
  } <{function_type = (f32) -> f32,
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_active>]}>
  // expected-error @below {{redefines rule 'rule_0' of its set}}
  enzyme.split_rule @rule_0 {
    enzyme.yield
  } <{function_type = (f32) -> f32,
      activity = [#enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_active>]}>
}

// -----

func.func @invalid_unknown_set(%x: f32) -> f32 {
  // expected-error @below {{'square_split_rules' does not reference a split rule set}}
  %r, %tape = enzyme.call_augmented_primal @square_split_rules[@rule_0](%x) : (f32) -> (f32, !enzyme.Tape)
  return %r : f32
}

// -----

func.func @square(%x: f32) -> f32 {
  return %x : f32
}

enzyme.split_rule_set @square_split_rules for @square {
}

func.func @invalid_unknown_rule(%dr: f32, %tape: !enzyme.Tape) -> f32 {
  // expected-error @below {{split rule set 'square_split_rules' has no rule 'rule_0'}}
  %dx = enzyme.call_reverse @square_split_rules[@rule_0](%dr, %tape) : (f32, !enzyme.Tape) -> f32
  return %dx : f32
}
