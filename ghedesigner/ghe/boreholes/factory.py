from pygfunction.boreholes import Borehole

from ghedesigner.enums import BHType
from ghedesigner.ghe.boreholes.coaxial_borehole import CoaxialPipe
from ghedesigner.ghe.boreholes.double_u_borehole import DoubleUTube
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil


def get_bhe_object(
    bhe_type: BHType,
    m_flow_borehole: float,
    fluid: Fluid,
    borehole: Borehole,
    pipe: Pipe,
    grout: Grout,
    soil: Soil,
):
    if bhe_type != pipe.type:
        raise ValueError(f"Borehole type {bhe_type!s} conflicts with pipe type {pipe.type.name}.")
    if bhe_type == BHType.SINGLEUTUBE:
        return SingleUTube(m_flow_borehole, fluid, borehole, pipe, grout, soil)
    elif bhe_type in (BHType.DOUBLEUTUBEPARALLEL, BHType.DOUBLEUTUBESERIES):
        return DoubleUTube(m_flow_borehole, fluid, borehole, pipe, grout, soil)
    elif bhe_type == BHType.COAXIAL:
        return CoaxialPipe(m_flow_borehole, fluid, borehole, pipe, grout, soil)
    else:
        raise TypeError("BHE type not implemented")
