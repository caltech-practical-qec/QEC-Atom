# Write the group dump of the finite GAP group `expression` in the element ordering
# `ordering` as JSON on standard output; scripts/pack_group_dump.py turns it into the
# .npz. Pure GAP, tested with GAP 4.11:
#
#   gap -q -c 'expression := "DirectProduct(CyclicGroup(12), CyclicGroup(6))";;
#       ordering := "monomial";;' scripts/group_dump.g < /dev/null > dump.json
#
# `< /dev/null` makes an unexpected GAP error exit instead of waiting for input.
# `ordering` is "sorted" (AsSSortedList(G)) or "monomial" (x^i y^j at position
# i * m + j, only for a direct product of two cyclic groups of orders l, m). Errors go
# to standard error with exit status 1. Element positions are 0-based. Each irrep is
# written as one d x d list of rows per element, each entry v as the exact pair
# [Conductor(v), CoeffsCyc(v, Conductor(v))]. The minimal generating set is written
# only for a solvable group, which MinimalGeneratingSet of GAP 4.11 assumes.

OnBreak := function()
    FORCE_QUIT_GAP(1);
end;;

DumpFail := function(message)
    local err;
    err := OutputTextFile("*errout*", false);
    SetPrintFormattingStatus(err, false);
    PrintTo(err, "group_dump.g: ", message, "\n");
    FORCE_QUIT_GAP(1);
end;;

DumpJsonString := function(s)
    s := ReplacedString(ReplacedString(s, "\\", "\\\\"), "\"", "\\\"");
    return Concatenation("\"", s, "\"");
end;;

# A rational coefficient that is not an integer becomes the string "p/q": printed as
# a number, p/q is not JSON.
DumpCyclotomic := function(v)
    local c;
    c := Conductor(v);
    return [c, List(CoeffsCyc(v, c), function(a)
        if IsInt(a) then
            return a;
        fi;
        return String(a);
    end)];
end;;

if not IsBound(expression) or not IsString(expression) then
    DumpFail("set the string `expression` before reading this file");
fi;
if not IsBound(ordering) or not ordering in ["sorted", "monomial"] then
    DumpFail("set `ordering` to \"sorted\" or \"monomial\" before reading this file");
fi;

G := EvalString(expression);;
if not IsGroup(G) or not IsFinite(G) then
    DumpFail(Concatenation(expression, " is not a finite group"));
fi;

# The first generator of each factor of a direct product, else GeneratorsOfGroup(G).
is_direct_product := HasDirectProductInfo(G);;
if is_direct_product then
    factors := DirectProductInfo(G).groups;;
    factor_generators := List([1 .. Length(factors)], function(k)
        local emb;
        emb := Embedding(G, k);
        return Image(emb, GeneratorsOfGroup(Source(emb))[1]);
    end);;
else
    factor_generators := GeneratorsOfGroup(G);;
fi;

if ordering = "sorted" then
    els := AsSSortedList(G);;
else
    if not is_direct_product or Length(factors) <> 2
            or not ForAll(factors, IsCyclic) then
        DumpFail("the monomial ordering needs a direct product of two cyclic groups");
    fi;
    x := factor_generators[1];;
    y := factor_generators[2];;
    l := Size(factors[1]);;
    m := Size(factors[2]);;
    if Order(x) <> l or Order(y) <> m then
        DumpFail("the first generator of a cyclic factor does not generate it");
    fi;
    els := Concatenation(List([0 .. l - 1], i -> List([0 .. m - 1], j -> x^i * y^j)));;
fi;
n := Length(els);;

table := List([1 .. n], i -> List([1 .. n], j -> Position(els, els[i] * els[j]) - 1));;
generators := List(factor_generators, g -> Position(els, g) - 1);;

# The irreps and the minimal generating set are those of the permutation group of the
# right translations, perms[i] being column i of the table. GAP's list order of the
# irreps and its minimal generating set depend on the element ordering through it.
perms := List([1 .. n], i -> PermList(List([1 .. n], j -> table[j][i] + 1)));;
H := Group(perms);;
irreps := IrreducibleRepresentations(H);;
is_solvable := IsSolvableGroup(H);;
if is_solvable then
    minimal_generating_set := List(MinimalGeneratingSet(H), g -> Position(perms, g) - 1);
fi;
irrep_matrices := List(irreps, rho -> List(perms,
    p -> List(Image(rho, p), row -> List(row, DumpCyclotomic))));;

# Unformatted output: GAP would otherwise wrap long lines with a backslash.
out := OutputTextUser();;
SetPrintFormattingStatus(out, false);
PrintTo(out, "{\"format_version\": 1",
    ", \"expression\": ", DumpJsonString(expression),
    ", \"ordering\": ", DumpJsonString(ordering),
    ", \"structure_description\": ", DumpJsonString(StructureDescription(G)),
    ", \"multiplication_table\": ", table,
    ", \"generators\": ", generators);
if is_solvable then
    PrintTo(out, ", \"minimal_generating_set\": ", minimal_generating_set);
fi;
PrintTo(out, ", \"irreps\": ", irrep_matrices, "}\n");
QUIT;
