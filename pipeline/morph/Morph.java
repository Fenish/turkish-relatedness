// Zemberek helper for the morph table. Run: java -cp "$ZEMBEREK/lib/*" Morph.java <mode> <in> <out> [threads]
//   analyze  : in = one surface per line -> surface \t analysis ;; analysis ...
//              analysis = itemLemma|POS|flags|chain|derivs|formatLong
//              flags: P proper, A abbrev, I informal, R runtime/unknown
//              chain: lemma per morpheme group (Zero derivations keep the previous lemma)
//              derivs: derivational morpheme id>target POS for groups 1..n
//   generate : in = lemma per line -> lemma \t surface \t morphemes
//   ascii    : in = ascii key per line -> key \t deasciified \t surface|chainLast|flags ;; ...
//              (diacritic-insensitive analysis, TurkishMorphology.ignoreDiacriticsInAnalysis)
import zemberek.core.turkish.PrimaryPos;
import zemberek.morphology.TurkishMorphology;
import zemberek.morphology.analysis.SingleAnalysis;
import zemberek.morphology.analysis.WordAnalysis;
import zemberek.morphology.generator.WordGenerator;
import zemberek.morphology.lexicon.DictionaryItem;
import zemberek.morphology.lexicon.RootLexicon;
import zemberek.normalization.deasciifier.Deasciifier;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Function;

public class Morph {
  static final Locale TR = Locale.forLanguageTag("tr");

  static String verbLemma(String stem) {
    for (int i = stem.length() - 1; i >= 0; i--) {
      char c = stem.charAt(i);
      if ("aıou".indexOf(c) >= 0) return stem + "mak";
      if ("eiöü".indexOf(c) >= 0) return stem + "mek";
    }
    return stem + "mek";
  }

  static String fixFinal(String s) {
    return s.endsWith("ğ") ? s.substring(0, s.length() - 1) + "k" : s;
  }

  static String encode(SingleAnalysis a, boolean surface) {
    DictionaryItem it = a.getDictionaryItem();
    StringBuilder flags = new StringBuilder();
    if (it.isProperNoun()) flags.append('P');
    if (it.isAbbreviation()) flags.append('A');
    if (a.containsInformalMorpheme()) flags.append('I');
    if (a.isUnknown() || a.isRuntime()) flags.append('R');
    SingleAnalysis.MorphemeGroup[] groups = a.getGroups();
    List<String> chain = new ArrayList<>();
    List<String> derivs = new ArrayList<>();
    chain.add(it.lemma);
    String prev = groups[0].surfaceForm();
    for (int i = 1; i < groups.length; i++) {
      SingleAnalysis.MorphemeGroup g = groups[i];
      SingleAnalysis.MorphemeData d = g.getMorphemes().get(0);
      derivs.add(d.morpheme.id + ">" + g.getPos().shortForm);
      if (d.morpheme.id.equals("Zero")) {
        chain.add(chain.get(chain.size() - 1));
      } else {
        String stem = fixFinal(prev + d.surface);
        chain.add(g.getPos() == PrimaryPos.Verb ? verbLemma(stem) : stem);
      }
      prev = prev + g.surfaceForm();
    }
    String head = surface ? a.surfaceForm() : it.lemma;
    return head + "|" + it.primaryPos.shortForm + "|" + flags + "|" + String.join(",", chain)
        + "|" + String.join(",", derivs) + "|" + a.formatLong().replace('|', '/');
  }

  static final String[][] NOUN = {
      {"A3pl"}, {"A3sg", "P1sg"}, {"A3sg", "P2sg"}, {"A3sg", "P3sg"}, {"A3sg", "P1pl"},
      {"A3sg", "Pnon", "Acc"}, {"A3sg", "Pnon", "Dat"}, {"A3sg", "Pnon", "Loc"},
      {"A3sg", "Pnon", "Abl"}, {"A3sg", "Pnon", "Ins"}, {"A3sg", "Pnon", "Gen"},
      {"A3pl", "Pnon", "Acc"}, {"A3pl", "Pnon", "Dat"}, {"A3pl", "Pnon", "Loc"},
      {"A3pl", "Pnon", "Abl"}, {"A3pl", "Pnon", "Ins"}, {"A3pl", "Pnon", "Gen"},
      {"A3pl", "P3sg"}, {"A3pl", "P1sg"}, {"A3pl", "P1pl"},
      {"A3sg", "P3sg", "Dat"}, {"A3sg", "P3sg", "Loc"}, {"A3sg", "P3sg", "Abl"},
      {"A3sg", "P1sg", "Dat"}, {"A3sg", "P1sg", "Loc"}, {"A3sg", "P1sg", "Abl"},
      {"A3sg", "P3sg", "Acc"}, {"A3sg", "P1sg", "Acc"}, {"A3sg", "P2sg", "Acc"},
      {"A3pl", "P3sg", "Acc"}, {"A3pl", "P3sg", "Dat"}, {"A3pl", "P3sg", "Loc"}, {"A3pl", "P3sg", "Abl"},
      {"A3pl", "P1pl", "Dat"}, {"A3pl", "P1pl", "Loc"}, {"A3pl", "P1pl", "Abl"}};
  static final String[][] VERB = {
      {"Past", "A3sg"}, {"Past", "A1sg"}, {"Past", "A3pl"}, {"Prog1", "A3sg"}, {"Prog1", "A1sg"},
      {"Fut", "A3sg"}, {"Aor", "A3sg"}, {"Neg", "Past", "A3sg"}, {"Neg", "Prog1", "A3sg"},
      {"Narr", "A3sg"}, {"Imp", "A2pl"}, {"Opt", "A1pl"}};

  public static void main(String[] args) throws Exception {
    String mode = args[0];
    List<String> in = Files.readAllLines(Paths.get(args[1]), StandardCharsets.UTF_8);
    int threads = args.length > 3 ? Integer.parseInt(args[3]) : 4;
    long t0 = System.currentTimeMillis();
    Function<String, String> fn;
    if (mode.equals("analyze")) {
      TurkishMorphology m = TurkishMorphology.builder().setLexicon(RootLexicon.getDefault())
          .disableUnidentifiedTokenAnalyzer().build();
      fn = w -> {
        WordAnalysis wa = m.analyze(w);
        StringJoiner sj = new StringJoiner(" ;; ");
        for (SingleAnalysis a : wa) sj.add(encode(a, false));
        return w + "\t" + sj;
      };
    } else if (mode.equals("generate")) {
      TurkishMorphology m = TurkishMorphology.createWithDefaults();
      WordGenerator gen = m.getWordGenerator();
      fn = lemma -> {
        Set<String> seen = new LinkedHashSet<>();
        for (DictionaryItem it : m.getLexicon().getMatchingItems(lemma)) {
          if (it.isProperNoun() || it.isAbbreviation()) continue;
          String[][] seqs = it.primaryPos == PrimaryPos.Noun ? NOUN
              : it.primaryPos == PrimaryPos.Verb ? VERB : null;
          if (seqs == null) continue;
          for (String[] seq : seqs) {
            try {
              for (WordGenerator.Result r : gen.generate(it, seq))
                seen.add(r.surface.toLowerCase(TR) + "\t" + String.join("+", seq));
            } catch (Exception e) {
              // unsupported morpheme sequence for this item
            }
          }
        }
        StringJoiner sj = new StringJoiner("\n");
        for (String s : seen) sj.add(lemma + "\t" + s);
        return sj.toString();
      };
    } else if (mode.equals("ascii")) {
      TurkishMorphology m = TurkishMorphology.builder().setLexicon(RootLexicon.getDefault())
          .ignoreDiacriticsInAnalysis().disableUnidentifiedTokenAnalyzer().build();
      fn = k -> {
        StringJoiner sj = new StringJoiner(" ;; ");
        for (SingleAnalysis a : m.analyze(k)) sj.add(encode(a, true));
        return k + "\t" + Deasciifier.deasciify(k) + "\t" + sj;
      };
    } else {
      throw new IllegalArgumentException("mode: analyze|generate|ascii");
    }
    ExecutorService ex = Executors.newFixedThreadPool(threads);
    int chunk = 5000;
    List<Future<String>> futs = new ArrayList<>();
    for (int i = 0; i < in.size(); i += chunk) {
      List<String> part = in.subList(i, Math.min(in.size(), i + chunk));
      futs.add(ex.submit(() -> {
        StringBuilder sb = new StringBuilder();
        for (String w : part) {
          w = w.strip();
          if (w.isEmpty()) continue;
          String r;
          try {
            r = fn.apply(w);
          } catch (Exception e) {
            r = mode.equals("generate") ? "" : w + "\t";
          }
          if (!r.isEmpty()) sb.append(r).append('\n');
        }
        return sb.toString();
      }));
    }
    try (Writer out = new BufferedWriter(new OutputStreamWriter(
        new FileOutputStream(args[2]), StandardCharsets.UTF_8))) {
      for (Future<String> f : futs) out.write(f.get());
    }
    ex.shutdown();
    System.err.printf("%s: %d inputs in %.1fs%n", mode, in.size(), (System.currentTimeMillis() - t0) / 1000.0);
  }
}
