use ndarray::{Array, ArrayBase};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orientation {
    #[default]
    NoRotation,
    Mirror,
    Clock180,
    Water,
    MirrorClock270,
    Clock90,
    MirrorClock90,
    Clock270,
    Unknown,
}

impl Orientation {
    pub fn inverse(&self) -> Self {
        match self {
            Self::Clock90 => Self::Clock270,
            Self::Clock270 => Self::Clock90,
            _ => *self,
        }
    }
}

impl Orientation {
    pub fn from_raw(flip: u8) -> Self {
        match flip {
            1 => Orientation::NoRotation,
            2 => Orientation::Mirror,
            3 => Orientation::Clock180,
            4 => Orientation::Water,
            5 => Orientation::MirrorClock270,
            6 => Orientation::Clock90,
            7 => Orientation::MirrorClock90,
            8 => Orientation::Clock270,
            _ => Orientation::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationFlag {
    Clock90,
    Clock180,
    Clock270,
}

impl RotationFlag {
    pub fn neg(&self) -> Self {
        match self {
            RotationFlag::Clock90 => RotationFlag::Clock270,
            RotationFlag::Clock180 => RotationFlag::Clock180,
            RotationFlag::Clock270 => RotationFlag::Clock90,
        }
    }

    pub fn to_orientation(&self) -> Orientation {
        match self {
            RotationFlag::Clock90 => Orientation::Clock90,
            RotationFlag::Clock180 => Orientation::Clock180,
            RotationFlag::Clock270 => Orientation::Clock270,
        }
    }
}

#[derive(Clone, Copy)]
pub enum FlipFlag {
    Mirror,
    Water,
    Both,
}

pub trait Orient<T: bytemuck::Pod, D: ndarray::Dimension> {
    fn flip(&self, flip: FlipFlag) -> Array<T, D>;
    fn rotate(&self, rotation: RotationFlag) -> Array<T, D>;
    fn owned(&self) -> Array<T, D>;

    fn unorient(&self, orientation: Orientation) -> Array<T, D>
    where
        Array<T, D>: Orient<T, D>,
        Self: ToOwned<Owned = Array<T, D>>,
    {
        let inverse_orientation = orientation.inverse();
        self.orient(inverse_orientation)

        // match orientation {
        //     Orientation::NoRotation | Orientation::Unknown => self.to_owned(),
        //     Orientation::Mirror => self.flip(FlipFlag::Mirror).to_owned(),
        //     Orientation::Clock180 => self.rotate(RotationFlag::Clock180),
        //     Orientation::Water => self.flip(FlipFlag::Water).to_owned(),
        //     Orientation::MirrorClock270 => self
        //         .rotate(RotationFlag::Clock90)
        //         .flip(FlipFlag::Mirror)
        //         .to_owned(),
        //     Orientation::Clock90 => self.rotate(RotationFlag::Clock270),
        //     Orientation::MirrorClock90 => self
        //         .rotate(RotationFlag::Clock270)
        //         .flip(FlipFlag::Mirror)
        //         .to_owned(),
        //     Orientation::Clock270 => self.rotate(RotationFlag::Clock90),
        // }
    }

    fn orient(&self, orientation: Orientation) -> Array<T, D>
    where
        Array<T, D>: Orient<T, D>,
    {
        match orientation {
            Orientation::NoRotation | Orientation::Unknown => self.owned(),
            Orientation::Mirror => self.flip(FlipFlag::Mirror).to_owned(),
            Orientation::Clock180 => self.rotate(RotationFlag::Clock180),
            Orientation::Water => self.flip(FlipFlag::Water).to_owned(),
            Orientation::MirrorClock270 => self
                .flip(FlipFlag::Mirror)
                .rotate(RotationFlag::Clock270)
                .to_owned(),
            Orientation::Clock90 => self.rotate(RotationFlag::Clock90),
            Orientation::MirrorClock90 => self
                .flip(FlipFlag::Mirror)
                .rotate(RotationFlag::Clock90)
                .to_owned(),
            Orientation::Clock270 => self.rotate(RotationFlag::Clock270),
        }
        .as_standard_layout()
        .to_owned()
    }
}

trait ImageDimension: ndarray::Dimension {}

impl ImageDimension for ndarray::Ix2 {}
impl ImageDimension for ndarray::Ix3 {}

impl<T, S, D> Orient<T, D> for ArrayBase<S, D>
where
    T: bytemuck::Pod,
    S: ndarray::Data<Elem = T>,
    D: ImageDimension,
{
    fn orient(&self, orientation: Orientation) -> Array<T, D> {
        use ndarray::Axis;

        let mut view = self.view();
        let rows = Axis(0);
        let cols = Axis(1);
        match orientation {
            Orientation::NoRotation | Orientation::Unknown => {}
            Orientation::Mirror => view.invert_axis(cols),
            Orientation::Water => view.invert_axis(rows),
            Orientation::Clock180 => {
                view.invert_axis(rows);
                view.invert_axis(cols);
            }
            Orientation::Clock90 => {
                view.swap_axes(0, 1);
                view.invert_axis(cols);
            }
            Orientation::Clock270 => {
                view.swap_axes(0, 1);
                view.invert_axis(rows);
            }
            Orientation::MirrorClock270 => view.swap_axes(0, 1),
            Orientation::MirrorClock90 => {
                view.swap_axes(0, 1);
                view.invert_axis(rows);
                view.invert_axis(cols);
            }
        }
        view.as_standard_layout().into_owned()
    }

    fn flip(&self, flip: FlipFlag) -> Array<T, D> {
        self.orient(match flip {
            FlipFlag::Mirror => Orientation::Mirror,
            FlipFlag::Water => Orientation::Water,
            FlipFlag::Both => Orientation::Clock180,
        })
    }

    fn rotate(&self, rotation: RotationFlag) -> Array<T, D> {
        self.orient(rotation.to_orientation())
    }

    fn owned(&self) -> Array<T, D> {
        self.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3, array, s};

    #[test]
    fn orientation_inverse_swaps_only_the_90s() {
        assert_eq!(Orientation::Clock90.inverse(), Orientation::Clock270);
        assert_eq!(Orientation::Clock270.inverse(), Orientation::Clock90);
        // Every other orientation is its own inverse.
        for o in [
            Orientation::NoRotation,
            Orientation::Mirror,
            Orientation::Clock180,
            Orientation::Water,
            Orientation::MirrorClock270,
            Orientation::MirrorClock90,
            Orientation::Unknown,
        ] {
            assert_eq!(o.inverse(), o);
        }
    }

    #[test]
    fn orientation_from_raw_maps_each_exif_value() {
        assert_eq!(Orientation::from_raw(1), Orientation::NoRotation);
        assert_eq!(Orientation::from_raw(2), Orientation::Mirror);
        assert_eq!(Orientation::from_raw(3), Orientation::Clock180);
        assert_eq!(Orientation::from_raw(4), Orientation::Water);
        assert_eq!(Orientation::from_raw(5), Orientation::MirrorClock270);
        assert_eq!(Orientation::from_raw(6), Orientation::Clock90);
        assert_eq!(Orientation::from_raw(7), Orientation::MirrorClock90);
        assert_eq!(Orientation::from_raw(8), Orientation::Clock270);
        // Anything outside 1..=8 is Unknown.
        assert_eq!(Orientation::from_raw(0), Orientation::Unknown);
        assert_eq!(Orientation::from_raw(9), Orientation::Unknown);
        assert_eq!(Orientation::from_raw(255), Orientation::Unknown);
    }

    #[test]
    fn rotation_flag_neg_reverses_direction() {
        assert_eq!(RotationFlag::Clock90.neg(), RotationFlag::Clock270);
        assert_eq!(RotationFlag::Clock180.neg(), RotationFlag::Clock180);
        assert_eq!(RotationFlag::Clock270.neg(), RotationFlag::Clock90);
    }

    #[test]
    fn rotation_flag_to_orientation() {
        assert_eq!(RotationFlag::Clock90.to_orientation(), Orientation::Clock90);
        assert_eq!(
            RotationFlag::Clock180.to_orientation(),
            Orientation::Clock180
        );
        assert_eq!(
            RotationFlag::Clock270.to_orientation(),
            Orientation::Clock270
        );
    }

    // A 2x3 array whose values encode (row, col) as row*10 + col, so a rotation
    // is only correct if every element lands in the right place.
    fn grid() -> Array2<i32> {
        array![[0, 1, 2], [10, 11, 12]]
    }

    #[test]
    fn rotate_clock90_then_clock270_is_identity() {
        let g = grid();
        let there = g.rotate(RotationFlag::Clock90);
        let back = there.rotate(RotationFlag::Clock270);
        assert_eq!(back, g);
    }

    #[test]
    fn rotate_clock90_places_bottom_left_at_top_left() {
        // Clockwise 90: the bottom-left element (10) becomes the new top-left.
        let g = grid();
        let r = g.rotate(RotationFlag::Clock90);
        assert_eq!(r.dim(), (3, 2));
        assert_eq!(r[[0, 0]], 10);
        assert_eq!(r[[0, 1]], 0);
        assert_eq!(r[[2, 1]], 2);
    }

    #[test]
    fn flip_mirror_reverses_columns() {
        let g = grid();
        let m = g.flip(FlipFlag::Mirror);
        assert_eq!(m, array![[2, 1, 0], [12, 11, 10]]);
    }

    #[test]
    fn flip_water_reverses_rows() {
        let g = grid();
        let w = g.flip(FlipFlag::Water);
        assert_eq!(w, array![[10, 11, 12], [0, 1, 2]]);
    }

    #[test]
    fn mirrored_quarter_turns_reflect_across_opposite_diagonals() {
        let image = grid();
        assert_eq!(
            image.orient(Orientation::MirrorClock270),
            array![[0, 10], [1, 11], [2, 12]]
        );
        assert_eq!(
            image.orient(Orientation::MirrorClock90),
            array![[12, 2], [11, 1], [10, 0]]
        );
    }

    #[test]
    fn rotate_packs_a_strided_rgb_crop_and_preserves_channels() {
        let image = Array3::from_shape_fn((2, 5, 3), |(y, x, c)| (100 * y + 10 * x + c) as u8);
        let crop = image.slice(s![..;-1, 1..5;2, ..]);
        let rotated = crop.rotate(RotationFlag::Clock90);

        assert_eq!(rotated.dim(), (2, 2, 3));
        assert_eq!(
            rotated.as_slice().unwrap(),
            &[10, 11, 12, 110, 111, 112, 30, 31, 32, 130, 131, 132]
        );
        assert_eq!(rotated.unorient(Orientation::Clock90), crop);
    }

    #[test]
    fn quarter_turn_handles_single_row_and_empty_images() {
        let row = array![[1, 2, 3]];
        assert_eq!(row.rotate(RotationFlag::Clock90), array![[1], [2], [3]]);

        for (rows, cols) in [(0, 4), (4, 0), (0, 0)] {
            let empty = Array3::<u8>::zeros((rows, cols, 3));
            let rotated = empty.rotate(RotationFlag::Clock90);
            assert_eq!(rotated.dim(), (cols, rows, 3));
            assert_eq!(rotated.unorient(Orientation::Clock90), empty);
        }
    }

    #[test]
    fn orient_unorient_round_trips() {
        let g = grid();
        for o in [
            Orientation::NoRotation,
            Orientation::Mirror,
            Orientation::Clock180,
            Orientation::Water,
            Orientation::Clock90,
            Orientation::Clock270,
            Orientation::MirrorClock270,
            Orientation::MirrorClock90,
            Orientation::Unknown,
        ] {
            let oriented = g.orient(o);
            let restored = oriented.unorient(o);
            assert_eq!(restored, g, "round trip failed for {o:?}");
        }
    }
}
