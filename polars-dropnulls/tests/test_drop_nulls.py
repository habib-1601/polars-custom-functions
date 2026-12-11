import itertools, random
import polars as pl, pytest
from polars.testing import assert_frame_equal
from polars_dropnulls import drop_nulls_c as f

KINDS = ('eager', 'lazy')
HOWS = list(itertools.product(['rows', 'columns'], ['any', 'all']))

def run(df, kind, **kw):
    r = f(df.lazy() if kind == 'lazy' else df, **kw)
    assert isinstance(r, pl.LazyFrame if kind == 'lazy' else pl.DataFrame)  # output type == input type
    return r.collect() if kind == 'lazy' else r

def expected(cols, subset, drop, how, n):
    """Plain-python reference (no polars). cols: {name: [values]}."""
    names, rows = list(cols), list(zip(*cols.values()))
    hit = (lambda nulls, total: nulls >= n) if how == 'any' else (lambda nulls, total: nulls == total)
    if drop == 'rows':
        idx = [names.index(c) for c in (subset or names)]
        return [r for r in rows if not hit(sum(r[j] is None for j in idx), len(idx))]
    sel = rows if subset is None else [rows[i] for i in subset]
    return [c for j, c in enumerate(names) if not hit(sum(r[j] is None for r in sel), len(sel))]

# ---------- random frames vs the reference, every combination ----------
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('drop,how', HOWS)
def test_random_vs_reference(kind, drop, how):
    rng = random.Random(42)
    for _ in range(300):
        h, w, p = rng.randint(1, 8), rng.randint(1, 6), rng.choice([0, .2, .5, .9, 1])
        cols = {f'c{i}': [None if rng.random() < p else rng.randint(0, 3) for _ in range(h)] for i in range(w)}
        df = pl.DataFrame(cols, schema={k: pl.Int64 for k in cols})
        n = rng.randint(1, 4)
        pool = list(cols) if drop == 'rows' else list(range(h))
        subset = rng.choice([None, rng.sample(pool, rng.randint(1, len(pool)))])
        got = run(df, kind, subset=subset, drop=drop, how=how, number_of_nulls=n)
        exp = expected(cols, subset, drop, how, n)
        if drop == 'rows': assert got.rows() == exp, (cols, subset, n)
        else: assert got.columns == exp, (cols, subset, n)

# ---------- exact values ----------
@pytest.fixture
def df(): return pl.DataFrame({'a': [1, None, 3, None], 'b': [None, None, 3, None], 'c': [1, 2, 3, 4]})

@pytest.mark.parametrize('kind', KINDS)
class TestValues:
    def test_rows_any(self, df, kind): assert run(df, kind)['c'].to_list() == [3]
    def test_rows_all(self, df, kind): assert run(df, kind, how='all')['c'].to_list() == [1, 2, 3, 4]
    def test_rows_subset(self, df, kind): assert run(df, kind, subset=['a'])['c'].to_list() == [1, 3]
    def test_rows_number_of_nulls(self, df, kind):
        assert run(df, kind, number_of_nulls=2)['c'].to_list() == [1, 3]  # rows with >= 2 nulls are dropped
    def test_rows_all_subset(self, df, kind): assert run(df, kind, subset=['a', 'b'], how='all')['c'].to_list() == [1, 3]
    def test_cols_any(self, df, kind): assert run(df, kind, drop='columns').columns == ['c']
    def test_cols_number_of_nulls(self, df, kind): assert run(df, kind, drop='columns', number_of_nulls=3).columns == ['a', 'c']
    def test_cols_all(self, df, kind): assert run(df, kind, drop='columns', how='all').columns == ['a', 'b', 'c']
    def test_cols_subset_rows(self, df, kind): assert run(df, kind, subset=[0, 1], drop='columns').columns == ['c']
    def test_cols_subset_negative(self, df, kind): assert run(df, kind, subset=[-1], drop='columns').columns == ['c']
    def test_cols_all_subset(self, df, kind): assert run(df, kind, subset=[0, 1], drop='columns', how='all').columns == ['a', 'c']
    def test_number_of_nulls_ignored_for_all(self, df, kind):
        assert_frame_equal(run(df, kind, how='all', number_of_nulls=3), run(df, kind, how='all'))
    def test_no_nulls_unchanged(self, kind):
        d = pl.DataFrame({'a': [1, 2], 'b': ['x', 'y']})
        for drop in ('rows', 'columns'): assert_frame_equal(run(d, kind, drop=drop), d)
    def test_schema_order_kept(self, df, kind): assert run(df, kind, how='all').schema == df.schema
    def test_does_not_mutate_input(self, df, kind):
        before = df.clone(); run(df, kind); run(df, kind, drop='columns'); assert_frame_equal(df, before)

# ---------- worst cases ----------
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('drop,how', HOWS)
class TestWorst:
    def test_zero_rows_returned_unchanged(self, kind, drop, how):
        d = pl.DataFrame(schema={'a': pl.Int64, 'b': pl.Utf8}); assert_frame_equal(run(d, kind, drop=drop, how=how), d)
    def test_zero_columns_returned_unchanged(self, kind, drop, how):
        assert run(pl.DataFrame(), kind, drop=drop, how=how).shape == (0, 0)
    def test_duplicate_subset(self, kind, drop, how):
        d = pl.DataFrame({'a': [1, None], 'b': [None, None]}); s = ['a'] if drop == 'rows' else [0]
        assert_frame_equal(run(d, kind, subset=s * 2, drop=drop, how=how), run(d, kind, subset=s, drop=drop, how=how))
    def test_nan_is_not_null(self, kind, drop, how):
        d = pl.DataFrame({'a': [float('nan'), 1.0]}); assert_frame_equal(run(d, kind, drop=drop, how=how), d)
    def test_nested_types(self, kind, drop, how):
        d = pl.DataFrame({'l': [[1], None], 's': [{'x': 1}, None], 'k': [1, 2]}); r = run(d, kind, drop=drop, how=how)
        if (drop, how) == ('rows', 'any'): assert r.height == 1
        if (drop, how) == ('columns', 'any'): assert r.columns == ['k']
    def test_many_dtypes(self, kind, drop, how):
        d = pl.DataFrame({'i': [1, None], 'f': [1.5, None], 's': ['a', None], 'b': [True, None], 'd': [None, None]}
                         ).with_columns(pl.col('i').cast(pl.Int8), pl.col('d').cast(pl.Date))
        run(d, kind, drop=drop, how=how)
    def test_wide_frame(self, kind, drop, how):
        d = pl.DataFrame({f'c{i}': [None if i % 2 else 1, 1] for i in range(2000)}); r = run(d, kind, drop=drop, how=how)
        if (drop, how) == ('columns', 'any'): assert r.width == 1000
        if (drop, how) == ('rows', 'any'): assert r.height == 1
    def test_missing_column_or_row(self, kind, drop, how):
        s = ['zzz'] if drop == 'rows' else [99]
        with pytest.raises((pl.exceptions.ColumnNotFoundError, pl.exceptions.OutOfBoundsError, IndexError)):
            run(pl.DataFrame({'a': [1]}), kind, subset=s, drop=drop, how=how)
    def test_odd_column_names(self, kind, drop, how):
        run(pl.DataFrame({'a b': [1, None], 'ü': [None, None], '': [1, 2], 'len': [1, 2]}),
            kind, drop=drop, how=how)

@pytest.mark.parametrize('kind', KINDS)
def test_column_named_len_or_height(kind):
    d = pl.DataFrame({'len': [1, None], 'height': [None, None], 'b': [1, 2]})
    assert run(d, kind, drop='columns').columns == ['b']

@pytest.mark.parametrize('kw', [
    dict(dataset=[1]), dict(subset='a'), dict(subset=('a',)), dict(subset=[]), dict(subset=[1]),          # rows need str
    dict(subset=[True], drop='columns'), dict(subset=['a'], drop='columns'), dict(subset=[0], drop='rows'),
    dict(drop='row'), dict(drop=None), dict(how='some'), dict(how=None),
    dict(number_of_nulls=0), dict(number_of_nulls=-1), dict(number_of_nulls=1.5), dict(number_of_nulls='2')])
def test_bad_args(kw):
    with pytest.raises(ValueError): f(**(dict(dataset=pl.DataFrame({'a': [1]})) | kw))

def test_big_lazy_columns():
    n = 200_000
    d = pl.LazyFrame({'a': pl.Series(range(n)), 'b': pl.Series([None] * n, dtype=pl.Int64), 'c': pl.Series([None] + list(range(n - 1)))})
    assert f(d, drop='columns').collect().columns == ['a']
    assert f(d, drop='columns', how='all').collect().columns == ['a', 'c']
    assert f(d, drop='columns', number_of_nulls=2).collect().columns == ['a', 'c']
    assert f(d, subset=[0], drop='columns').collect().columns == ['a']  # row 0 is (0, None, None)

def test_rows_path_stays_lazy():  # must only build a plan, never execute
    lf = pl.LazyFrame({'a': [1, None]}).map_batches(lambda s: (_ for _ in ()).throw(AssertionError('executed')))
    assert isinstance(f(lf), pl.LazyFrame)
