"""Each published artifact is complete, even across overlapping or failed writes."""

import errno
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from random import Random
from stat import S_IMODE
from tempfile import TemporaryDirectory
from threading import Event, current_thread
from unittest import TestCase
from unittest.mock import patch

from constrain import synthesizer
from constrain.synthesizer import write_artifacts


class TestConcurrentArtifactWrites(TestCase):
    def _exercise(self, out: Path, action: str) -> None:
        paths = [out / "prompt.md", out / "constraints.yaml"]
        overwrite = action != "exclusive"
        paused = Event()
        ready = Event()
        resume = Event()
        original_open = Path.open

        def pause() -> None:
            paused.set()
            ready.set()
            resume.wait()

        @contextmanager
        def controlled_open(path, *args, **kwargs):
            # Pause before opening the staged file for exclusive creation
            # and interruption. Only the short overwrite holds an
            # open descriptor while the long writer publishes.
            if action != "overlap":
                pause()
            with original_open(path, *args, **kwargs) as stream:
                if action == "overlap":
                    stream.write("A")
                    stream.flush()
                    stream.seek(0)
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
            # Wake the reader even if the writer exits before opening the file.
            short.add_done_callback(lambda _: ready.set())
            try:
                ready.wait()
                self.assertTrue(paused.is_set(), "First writer did not reach open")
                if action == "overlap":
                    self.assertFalse(paths[0].exists(), "Reader saw an unfinished prompt")
                result = write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=overwrite)
                self.assertEqual(result, paths)
                self.assertEqual(paths[0].read_bytes(), b"BBBBBBBB")
                self.assertEqual(paths[1].read_bytes(), b"- BBBBBBBB")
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

    def test_overwrite_preserves_private_permissions(self) -> None:
        with TemporaryDirectory() as directory:
            out = Path(directory)
            prompt, constraints = write_artifacts("AA", "- AA", out)
            prompt.chmod(0o600)
            constraints.chmod(0o640)

            written = write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=True)

            self.assertEqual(written, [prompt, constraints])
            self.assertEqual(set(out.iterdir()), set(written))
            self.assertEqual(prompt.read_bytes(), b"BBBBBBBB")
            self.assertEqual(constraints.read_bytes(), b"- BBBBBBBB")
            if os.name == "posix":
                self.assertEqual(S_IMODE(prompt.stat().st_mode), 0o600)
                self.assertEqual(S_IMODE(constraints.stat().st_mode), 0o640)

    def test_private_creator_wins_initial_publication_race(self) -> None:
        for mask in (0o022, 0o077):
            with self.subTest(mask=oct(mask)):
                previous = os.umask(mask)
                try:
                    self._private_creator_race()
                finally:
                    os.umask(previous)

    def _private_creator_race(self) -> None:
        with TemporaryDirectory() as directory:
            out = Path(directory)
            prompt = out / "prompt.md"
            created = []
            link = Path.hardlink_to

            def race(path, staged):
                if path == prompt and not path.exists():
                    path.write_bytes(b"AA")
                    path.chmod(0o600)
                    created.append(path)
                link(path, staged)

            with patch.object(Path, "hardlink_to", race):
                write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=True)
            self.assertEqual(created, [prompt])
            self.assertEqual(prompt.read_bytes(), b"BBBBBBBB")
            if os.name == "posix":
                self.assertEqual(S_IMODE(prompt.stat().st_mode), 0o600)

    def test_exclusive_conflict_after_preflight(self) -> None:
        for fallback in (False, True):
            with self.subTest(fallback=fallback), TemporaryDirectory() as directory:
                out = Path(directory)
                prompt = out / "prompt.md"
                link = Path.hardlink_to

                def race(path, staged):
                    if path == prompt:
                        path.write_bytes(b"AA")
                    if fallback:
                        raise OSError(errno.ENOTSUP, "unsupported")
                    link(path, staged)

                with patch.object(Path, "hardlink_to", race):
                    with self.assertRaises(FileExistsError):
                        write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=False)
                self.assertEqual(list(out.iterdir()), [prompt])
                self.assertEqual(prompt.read_bytes(), b"AA")

                prompt.unlink()
                paths = write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=False)
                self.assertEqual(paths, [prompt, out / "constraints.yaml"])
                self.assertEqual([p.read_bytes() for p in paths], [b"BBBBBBBB", b"- BBBBBBBB"])

    def test_read_only_prompt_rejects_overwrite(self) -> None:
        with TemporaryDirectory() as directory:
            out = Path(directory)
            paths = write_artifacts("AA", "- AA", out)
            prompt = paths[0]
            prompt.chmod(0o444)
            try:
                with self.assertRaises(PermissionError):
                    write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=True)
                self.assertEqual(set(out.iterdir()), set(paths))
                self.assertEqual([p.read_bytes() for p in paths], [b"AA", b"- AA"])
            finally:
                prompt.chmod(0o600)

            written = write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=True)
            self.assertEqual(written, paths)
            self.assertEqual(prompt.read_bytes(), b"BBBBBBBB")

    def test_no_hard_links(self) -> None:
        with TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(Path, "hardlink_to", side_effect=OSError(errno.ENOTSUP, "unsupported")):
                paths = write_artifacts("AA", "- AA", out)
                self.assertEqual(set(out.iterdir()), set(paths))
                self.assertEqual([p.read_bytes() for p in paths], [b"AA", b"- AA"])
                self._exercise(out / "exclusive", "exclusive")

    def test_refuse_unpreserved_access_controls(self) -> None:
        with TemporaryDirectory() as directory:
            out = Path(directory)
            paths = write_artifacts("AA", "- AA", out)
            if os.name == "nt":
                mismatch = patch("constrain.synthesizer._windows_security",
                                 side_effect=[b"private", b"default"])
            else:
                mismatch = patch("constrain.synthesizer._has_acl", return_value=True)
            with mismatch, self.assertRaises(PermissionError):
                write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=True)
            self.assertEqual(set(out.iterdir()), set(paths))
            self.assertEqual([p.read_bytes() for p in paths], [b"AA", b"- AA"])

    def test_refuse_changed_owner(self) -> None:
        with TemporaryDirectory() as directory:
            out = Path(directory)
            paths = write_artifacts("AA", "- AA", out)
            original = Path.lstat

            def different_owner(path):
                info = original(path)
                if path == paths[0]:
                    fields = list(info)
                    fields[4] = info.st_uid + 1
                    return os.stat_result(fields)
                return info

            if os.name == "nt":
                mismatch = patch("constrain.synthesizer._windows_security",
                                 side_effect=[b"owner1", b"owner2"])
            else:
                mismatch = patch.object(Path, "lstat", different_owner)
            with mismatch, self.assertRaises(PermissionError):
                write_artifacts("BBBBBBBB", "- BBBBBBBB", out, overwrite=True)
            self.assertEqual(set(out.iterdir()), set(paths))
            self.assertEqual([p.read_bytes() for p in paths], [b"AA", b"- AA"])

    def test_dangling_link_conflicts_before_publication(self) -> None:
        with TemporaryDirectory() as directory:
            out = Path(directory)
            link = out / "constraints.yaml"
            link.symlink_to(out / "missing")
            for overwrite in (False, True):
                with patch.object(
                    synthesizer, "_publish_new", wraps=synthesizer._publish_new
                ) as publish:
                    with self.assertRaises(FileExistsError):
                        write_artifacts("AA", "- AA", out, overwrite=overwrite)
                    publish.assert_not_called()
                self.assertEqual(list(out.iterdir()), [link])
                self.assertTrue(link.is_symlink())

            link.unlink()
            self.assertEqual(write_artifacts("AA", "- AA", out), [out / "prompt.md", link])

    def test_scheduling_delay_does_not_fail_publication(self) -> None:
        class DelayedEvent(Event):
            def wait(self, timeout=None):
                if timeout is not None:
                    raise AssertionError("Writer coordination depends on a deadline")
                return super().wait()

        with TemporaryDirectory() as directory:
            out = Path(directory)
            self._exercise(out / "control", "overlap")
            with patch(f"{__name__}.Event", DelayedEvent):
                self._exercise(out / "delayed", "overlap")

    def test_seeded_publication(self) -> None:
        for seed in range(10):
            actions = Random(seed).choices(
                ("overlap", "interrupt", "exclusive"), weights=(4, 3, 3), k=50
            )
            for index, action in enumerate(actions):
                with self.subTest(seed=seed, index=index, action=action):
                    with TemporaryDirectory() as directory:
                        self._exercise(Path(directory), action)
