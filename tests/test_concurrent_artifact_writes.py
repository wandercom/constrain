"""Each published artifact is complete, even across overlapping or failed writes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Event, current_thread
from unittest import TestCase
from unittest.mock import patch

from constrain.synthesizer import write_artifacts


class TestConcurrentArtifactWrites(TestCase):
    def _exercise(self, out: Path, action: str) -> None:
        paths = [out / "prompt.md", out / "constraints.yaml"]
        overwrite = action != "exclusive"
        paused = Event()
        resume = Event()
        original_open = Path.open

        def pause() -> None:
            paused.set()
            if not resume.wait(5):
                raise TimeoutError("Second writer did not finish")

        @contextmanager
        def controlled_open(path, *args, **kwargs):
            # Stop after preflight but before truncation for the late creator
            # and the interrupted writer. Only the short overwrite holds an
            # open descriptor while the long writer publishes.
            if action != "overlap":
                pause()
            with original_open(path, *args, **kwargs) as stream:
                if action == "overlap":
                    pause()
                if action == "interrupt":
                    raise InterruptedError("Interrupted after opening prompt")
                yield stream

        def short_writer() -> list[Path]:
            worker = current_thread()

            def intercept(path, *args, **kwargs):
                if current_thread() is worker and not paused.is_set():
                    return controlled_open(path, *args, **kwargs)
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", intercept):
                return write_artifacts("AA", "- AA", out, overwrite=overwrite)

        with ThreadPoolExecutor(max_workers=1) as pool:
            short = pool.submit(short_writer)
            try:
                self.assertTrue(paused.wait(5), "First writer did not reach open")
                result = write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=overwrite)
                self.assertEqual(result, paths)
            finally:
                resume.set()
            if action == "overlap":
                self.assertEqual(short.result(), paths)
            else:
                error = InterruptedError if overwrite else FileExistsError
                with self.assertRaises(error):
                    short.result()

        winner = b"AA" if action == "overlap" else b"BBBBBBBB"
        self.assertEqual(set(out.iterdir()), set(paths))
        self.assertEqual(paths[0].read_bytes(), winner)
        self.assertEqual(paths[1].read_bytes(), b"- " + winner)

    def test_seeded_publication(self) -> None:
        for seed in range(10):
            actions = Random(seed).choices(
                ("overlap", "interrupt", "exclusive"), weights=(4, 3, 3), k=50
            )
            for index, action in enumerate(actions):
                with self.subTest(seed=seed, index=index, action=action):
                    with TemporaryDirectory() as directory:
                        self._exercise(Path(directory), action)
