// Included inside a Stan functions block. Inputs describe one common sample.
// Antibody exceedance probabilities must be supplied by the measurement model.
real nested_serology_lpmf(array[] int counts, vector exceedance_probability) {
  int K = size(counts);
  vector[K] probability;
  if (K < 2 || num_elements(exceedance_probability) != K - 1)
    reject("Nested serology category/probability dimensions disagree");
  for (k in 1:(K - 1)) {
    if (is_nan(exceedance_probability[k]) || exceedance_probability[k] < 0
        || exceedance_probability[k] > 1)
      reject("Nested serology probability outside [0,1]");
  }
  probability[1] = 1 - exceedance_probability[1];
  if (K > 2) {
    for (k in 2:(K - 1)) {
      probability[k] = exceedance_probability[k - 1] - exceedance_probability[k];
      if (probability[k] < 0)
        reject("Nested serology exceedance probabilities not decreasing");
    }
  }
  probability[K] = exceedance_probability[K - 1];
  return multinomial_lpmf(counts | probability);
}
