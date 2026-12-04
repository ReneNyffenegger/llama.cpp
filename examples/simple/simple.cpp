#include "llama.h"
#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../src/llama-vocab.h" // In order to call vocab->type_name())

// fill the batch with tokens at consecutive positions starting from pos_0, output logits only for the last one
static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf [-n n_predict] [-ngl n_gpu_layers] [prompt]\n", argv[0]);
    printf("\n");
}

int main(int argc, char ** argv) {
//  std::setlocale(LC_NUMERIC, "C");

    // path to the model gguf file
//  std::string model_path;
    std::string model_path = "models/Llama-2-7B-Q4_0.gguf";
    // prompt to generate text from
//  std::string prompt = "Hello my name is";
    std::string prompt = "Apple, Banana, Cherry, Date, ";
    // number of layers to offload to the GPU
//  int ngl = 99;
    // number of tokens to predict
    int n_predict = 32;

    // parse command line arguments

//  {
//      int i = 1;
//      for (; i < argc; i++) {
//          if (strcmp(argv[i], "-m") == 0) {
//              if (i + 1 < argc) {
//                  model_path = argv[++i];
//              } else {
//                  print_usage(argc, argv);
//                  return 1;
//              }
//          }
//          else if (strcmp(argv[i], "-n") == 0) {
//              if (i + 1 < argc) {
//                  try {
//                      n_predict = std::stoi(argv[++i]);
//                  } catch (...) {
//                      print_usage(argc, argv);
//                      return 1;
//                  }
//              } else {
//                  print_usage(argc, argv);
//                  return 1;
//              }
//          } /* else if (strcmp(argv[i], "-ngl") == 0) {
//              if (i + 1 < argc) {
//                  try {
//                      ngl = std::stoi(argv[++i]);
//                  } catch (...) {
//                      print_usage(argc, argv);
//                      return 1;
//                  }
//              } else {
//                  print_usage(argc, argv);
//                  return 1;
//              }
//          } */ else {
//              // prompt starts here
//              break;
//          }
//      }
//      if (model_path.empty()) {
//          print_usage(argc, argv);
//          return 1;
//      }
//      if (i < argc) {
//          prompt = argv[i++];
//          for (; i < argc; i++) {
//              prompt += " ";
//              prompt += argv[i];
//          }
//      }
//  }

 // tq84: Do not print log messages: ---------------------------------------------------
    llama_log_set([](ggml_log_level level, const char * /*text*/, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) {
         // fputs(text, stderr);
        }
    }, nullptr);
 // ------------------------------------------------------------------------------

 // tq84: Is this needed?
 // llama_backend_init();
 // printf("TQ84: after llama_backend_init\n");

    // initialize the model

    llama_model_params model_params = llama_model_default_params();
//  model_params.n_gpu_layers = ngl;
//  model_params.n_gpu_layers = 99; // number of layers to offload to the GPU

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);

    if (model == NULL) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    printf("vocab type: %s\n", vocab->type_name().c_str());
    vocab->print_info(); // uses logging (which currently is turned off).

    // tokenize the prompt

    // Find the number of tokens in the prompt
    // TODO TQ84: Can finding the number of tokens and assigning it to prompt_tokens 
    //            not be done in one step?
    const int nof_tokens = -llama_tokenize(
       vocab,
       prompt.c_str(), // text
       prompt.size(),  // text_lein
       NULL,           // tokens (llama_token*)
       0,              // n_tokens_max,
       true,           // add_special
       true            // parse_special
    );

    printf("TQ84: nof_tokens = %d\n", nof_tokens);

    // allocate space for the tokens and tokenize the prompt
    std::vector<llama_token> prompt_tokens(nof_tokens);
    if (llama_tokenize(
        vocab, prompt.c_str(),
        prompt.size(),
        prompt_tokens.data(),
        prompt_tokens.size(),
        true,
        true) < 0
    ) {
        fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
        return 1;
    }

    // initialize the context

    llama_context_params ctx_params = llama_context_default_params();
    // n_ctx is the context size
    ctx_params.n_ctx = nof_tokens + n_predict - 1;
    // n_batch is the maximum number of tokens that can be processed in a single call to llama_decode
    ctx_params.n_batch = nof_tokens;
    // enable performance counters
    ctx_params.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (ctx == NULL) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        return 1;
    }

    // initialize the sampler

//  auto sparams = llama_sampler_chain_default_params();
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);

    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

 // Print the prompt token-by-token
 // This loop is for information and not necessary for inference.
    for (llama_token token_id : prompt_tokens) {
        char buf[128];

        int token_text_len = llama_token_to_piece( // Calls vocab->token_to_piece under the hood
           vocab,
           token_id,
           buf,
           sizeof(buf),
           0,
           true
        );

        if (token_text_len < 0) {
            fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
            return 1;
        }
//      printf("  token_id = %d: \n", token_id, token_text_len);
        std::string s(buf, token_text_len);
        printf("token: %6d (%s)\n", token_id, s.c_str());
    }

    // prepare a batch for the prompt

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    int nof_tokens_cur_batch = nof_tokens; // number of tokens in the current batch

    batch_set_tokens(batch, prompt_tokens.data(), nof_tokens, 0);

    if (llama_model_has_encoder(model)) {
        printf("TQ84 llama_model_has_encoder\n");
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch)) {
            fprintf(stderr, "%s : failed to eval\n", __func__);
            return 1;
        }

        llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
        if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
            decoder_start_token_id = llama_vocab_bos(vocab);
        }

        batch_set_tokens(batch, &decoder_start_token_id, 1, 0);
        nof_tokens_cur_batch = 1;
    }
    else {
        printf("TQ84 NOT llama_model_has_encoder\n");
    }

    // main loop

    const auto t_main_start = ggml_time_us();
    int n_decode = 0;
    llama_token new_token_id;
 // Keep generated text separate from diagnostic output.
    std::string generated_text;

    for (int n_pos = 0; n_pos + nof_tokens_cur_batch < nof_tokens + n_predict; ) {
        // evaluate the current batch with the transformer model
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            fprintf(stderr, "%s : failed to eval, return code %d\n", __func__, 1);
            return 1;
        }

        n_pos += nof_tokens_cur_batch;

        // sample the next token
        {
            new_token_id = llama_sampler_sample(smpl, ctx, -1);

            // is it an end of generation?
            if (llama_vocab_is_eog(vocab, new_token_id)) {
                break;
            }

            char buf[128];
            int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
            if (n < 0) {
                fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
                return 1;
            }
         // Collect each piece until generation is complete.
            generated_text.append(buf, n);

            // prepare the next batch with the sampled token
            batch_set_tokens(batch, &new_token_id, 1, n_pos);
            nof_tokens_cur_batch = 1;

            n_decode += 1;
        }
    }

    const auto t_main_end = ggml_time_us();

    fprintf(stderr, "%s: decoded %d tokens in %.2f s, speed: %.2f t/s\n",
            __func__, n_decode, (t_main_end - t_main_start) / 1000000.0f, n_decode / ((t_main_end - t_main_start) / 1000000.0f));

    fprintf(stderr, "\n");
    llama_perf_sampler_print(smpl);
    llama_perf_context_print(ctx);
    fprintf(stderr, "\n");

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

 // Print the generated text after all processing and cleanup.
    printf("%s\n", generated_text.c_str());

    return 0;
}
